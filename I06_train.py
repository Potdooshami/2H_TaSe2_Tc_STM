"""I06: ResNet34 인코더 U-Net 으로 DW 4 클래스 분할 (else, rdw, gdw, bdw) 학습.

입력: unet_data/i06_dataset.npz (I06_unet.py 의 "데이터셋 저장" 버튼으로 만듦)
  x097 (2048, 2048) 정규화 토포, y097 (2048, 2048) 라벨 0..3, val_cols = 512 (왼쪽 열 = 검증),
  x035 (512, 512) 테스트 입력 (정답 없음)
출력 (unet_data/):
  i06_resunet.pt      검증 벽 F1 이 가장 좋은 가중치
  i06_train_log.csv   평가 기록
  i06_pred.npz        097 전체와 035 의 클래스 확률 (best 가중치)

실행: 2Hvenv\\Scripts\\python.exe I06_train.py [--iters 4000]
"""
import argparse
import csv
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

p = argparse.ArgumentParser()
p.add_argument("--iters", type=int, default=4000)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--patch", type=int, default=256)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--eval_every", type=int, default=200)
p.add_argument("--pretrained", type=int, default=1, help="ImageNet 가중치로 인코더 시작 (1) / 처음부터 (0)")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")

# ---------------------------------------------------------------- 데이터
d = np.load("unet_data/i06_dataset.npz")
x097, y097, vc = d["x097"], d["y097"], int(d["val_cols"])
x035 = d["x035"]
print("label made with dw_thick", float(d["dw_thick"]), "dw_band", int(d["dw_band"]), "min_dom_area", int(d["min_dom_area"]))
xtr, ytr = x097[:, vc:], y097[:, vc:]  # 학습 영역 (오른쪽 1536 열)
xva, yva = x097[:, :vc], y097[:, :vc]  # 검증 영역 (왼쪽 512 열)

# 클래스 가중치: 빈도의 -1/2 제곱 (벽이 2.5 % 뿐이라 else 에 끌려가지 않게), 평균 1 로 맞춤
freq = np.bincount(ytr.ravel(), minlength=4) / ytr.size
cw = freq ** -0.5
cw = cw / cw.mean()
print("train class freq", np.round(freq * 100, 2), "weights", np.round(cw, 2))
cw_t = torch.tensor(cw, dtype=torch.float32, device=dev)


def batch():
    # 학습 영역 안에서 무작위 패치. 기하 증강(회전, 뒤집기)은 하지 않음: 벽 종류(r/g/b)가 대칭 변환에서
    # 어떻게 바뀌는지 아직 정하지 않았으므로. 밝기 증강만: 대비 0.8~1.2 배, 오프셋 ±0.2, 잡음 σ 0~0.2
    P = args.patch
    xs, ys = [], []
    for _ in range(args.batch):
        i = rng.integers(0, xtr.shape[0] - P + 1)
        j = rng.integers(0, xtr.shape[1] - P + 1)
        x = xtr[i:i + P, j:j + P] * rng.uniform(0.8, 1.2) + rng.uniform(-0.2, 0.2)
        x = x + rng.normal(0, rng.uniform(0, 0.2), x.shape)
        xs.append(x)
        ys.append(ytr[i:i + P, j:j + P])
    x = torch.tensor(np.stack(xs)[:, None], dtype=torch.float32, device=dev)
    y = torch.tensor(np.stack(ys), dtype=torch.long, device=dev)
    return x, y


# ---------------------------------------------------------------- 모델
class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if skip is not None:
            x = torch.cat([x, skip], 1)
        return self.conv(x)


class ResUNet(nn.Module):
    """torchvision ResNet34 인코더 + U-Net 디코더. 입력 1 채널, 출력 n_cls 채널, 크기는 32 의 배수."""

    def __init__(self, n_cls=4, pretrained=True):
        super().__init__()
        w = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet34(weights=w)
        # 1 채널 입력: 사전학습 conv1 가중치를 RGB 채널 합으로
        c1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        c1.weight.data = r.conv1.weight.data.sum(1, keepdim=True)
        self.stem = nn.Sequential(c1, r.bn1, r.relu)  # /2, 64
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4  # /4 64, /8 128, /16 256, /32 512
        self.u4 = Up(512, 256, 256)
        self.u3 = Up(256, 128, 128)
        self.u2 = Up(128, 64, 64)
        self.u1 = Up(64, 64, 32)
        self.u0 = Up(32, 0, 16)
        self.head = nn.Conv2d(16, n_cls, 1)

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.l1(self.pool(s0))
        s2 = self.l2(s1)
        s3 = self.l3(s2)
        s4 = self.l4(s3)
        y = self.u4(s4, s3)
        y = self.u3(y, s2)
        y = self.u2(y, s1)
        y = self.u1(y, s0)
        y = self.u0(y)
        return self.head(y)


model = ResUNet(pretrained=bool(args.pretrained)).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.iters, pct_start=0.1)


def loss_fn(logit, y):
    # 가중 교차엔트로피 + 벽 3 클래스 soft Dice
    ce = F.cross_entropy(logit, y, weight=cw_t)
    prob = logit.softmax(1)[:, 1:]
    oh = F.one_hot(y, 4).permute(0, 3, 1, 2)[:, 1:].float()
    inter = (prob * oh).sum((0, 2, 3))
    dice = 1 - (2 * inter + 1) / (prob.sum((0, 2, 3)) + oh.sum((0, 2, 3)) + 1)
    return ce + dice.mean()


@torch.no_grad()
def predict(x2d):
    model.eval()
    x = torch.tensor(x2d[None, None], dtype=torch.float32, device=dev)
    prob = model(x).softmax(1)[0].cpu().numpy()
    model.train()
    return prob


def wall_scores(pred, y, tol=2):
    # 클래스별 IoU 와, 위치 허용오차 tol px 를 둔 precision / recall / F1
    # (가는 벽은 1~2 px 어긋나도 IoU 가 크게 떨어지므로 허용오차 지표를 함께 봄)
    pt = torch.tensor(pred, device=dev)
    yt = torch.tensor(y, device=dev)
    out = {}
    k = 2 * tol + 1
    for c, name in [(1, "r"), (2, "g"), (3, "b")]:
        pm, ym = (pt == c).float(), (yt == c).float()
        inter, union = (pm * ym).sum(), ((pm + ym) > 0).float().sum()
        ym_d = F.max_pool2d(ym[None, None], k, 1, tol)[0, 0]
        pm_d = F.max_pool2d(pm[None, None], k, 1, tol)[0, 0]
        prec = (pm * ym_d).sum() / pm.sum().clamp(min=1)
        rec = (ym * pm_d).sum() / ym.sum().clamp(min=1)
        out[f"iou_{name}"] = float(inter / union.clamp(min=1))
        out[f"f1_{name}"] = float(2 * prec * rec / (prec + rec).clamp(min=1e-9))
    out["f1_mean"] = float(np.mean([out["f1_r"], out["f1_g"], out["f1_b"]]))
    return out


# ---------------------------------------------------------------- 학습
log_f = open("unet_data/i06_train_log.csv", "w", newline="")
log = None
best, t0, run = -1.0, time.time(), []
for it in range(1, args.iters + 1):
    x, y = batch()
    loss = loss_fn(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
    run.append(loss.item())
    if it % args.eval_every == 0 or it == args.iters:
        prob = predict(xva)
        vloss = float(F.nll_loss(torch.log(torch.tensor(prob[None]).clamp(min=1e-8)), torch.tensor(yva[None].astype(np.int64)),
                                 weight=torch.tensor(cw, dtype=torch.float32)))
        sc = wall_scores(prob.argmax(0), yva)
        row = dict(iter=it, train_loss=np.mean(run), val_ce=vloss, **sc, sec=time.time() - t0)
        run = []
        if log is None:
            log = csv.DictWriter(log_f, fieldnames=list(row))
            log.writeheader()
        log.writerow(row)
        log_f.flush()
        tag = ""
        if sc["f1_mean"] > best:
            best = sc["f1_mean"]
            torch.save(model.state_dict(), "unet_data/i06_resunet.pt")
            tag = " *best"
        print(f"it {it:5d} train {row['train_loss']:.3f} val_ce {vloss:.3f} "
              f"F1(r,g,b) {sc['f1_r']:.3f} {sc['f1_g']:.3f} {sc['f1_b']:.3f} "
              f"IoU(r,g,b) {sc['iou_r']:.3f} {sc['iou_g']:.3f} {sc['iou_b']:.3f} {row['sec']:.0f}s{tag}", flush=True)
log_f.close()

# ---------------------------------------------------------------- 최종 예측 (best 가중치)
model.load_state_dict(torch.load("unet_data/i06_resunet.pt", map_location=dev))
p097 = predict(x097)
p035 = predict(x035)
np.savez_compressed("unet_data/i06_pred.npz", p097=p097.astype(np.float16), p035=p035.astype(np.float16), best_f1=best)
print("done. best val F1 mean", round(best, 3))
