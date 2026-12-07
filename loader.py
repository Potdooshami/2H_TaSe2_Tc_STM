# load data fraction and intergrate it---------------------------------------------
import pickle
import pandas as pd
with open('dataCache/pa.pkl','rb') as f:
    pa = pickle.load(f)
    # 1st index: phase or amplitude
    # 2nd index: temperature
    # 3rd index: k123
with open('dataCache/hddf.pkl','rb') as f:
    df = pickle.load(f)
with open('C02_arrcln.pkl', 'rb') as f:
    arr_cln, pk_choose = pickle.load(f)
with open('C02_angle.pkl', 'rb') as f:
    angle_restores = pickle.load(f)    

new_dt = {'fns':'110K_highres',
    'arr_clns':arr_cln,
    'colors':'#1f77b4',
    'nms':'110K(2)',
    'Ts':110,
    'nano':40,
    'sz':1024,
    'pxl20nm':512,
    'k123':pk_choose}
pa[0].append(angle_restores)    
df = pd.concat([df, pd.DataFrame([new_dt])], ignore_index=True)
def from_H012():
    with open('dataCache/h01.pkl','rb') as f:
        dt_h01 = pickle.load(f)
    with open('dataCache/h02.pkl','rb') as f:
        dt_h02 = pickle.load(f)
    df = pd.DataFrame([dt_h01,dt_h02])
    return df
df_h = from_H012()
df = pd.concat([df, df_h], ignore_index=True,join='inner')
pa[0].append(df_h['phase'][0])
pa[0].append(df_h['phase'][1])

# phase correcting---------------------------------------------------------------
phi1 = -2.8
phi2 = 1.5
phi3 = 3
phis = [phi1,phi2,phi3]
for ik in range(3): #add a constant guage
    pa[0][5][ik] = pa[0][5][ik] - phis[ik]
for idt in range(len(pa[0])):
    for ik in range(3): # change a guage
        pa[0][idt][ik] = -pa[0][idt][ik]    

def load_C05(pa=pa,df=df):
    idx_ordered= [0,4,2,5,3,1]
    idx_final = [idx_ordered[i] for i in [0, 3, 4, 5]]
    # k1, k2 순서를 바꾼 새 리스트를 만든다. 넘겨받은 pa, df 는 건드리지 않으므로 여러 번 불러도 결과가 같다
    p = [[ph[1], ph[0], *ph[2:]] for ph in pa[0]]
    df = df.copy()
    df['phase'] = p
    df = df.iloc[idx_final]
    return df
def load_H03(pa=pa,df=df):    
    idx_final = [0,6,7,5,3,1]
    # k1, k2 순서를 바꾼 새 리스트를 만든다. 넘겨받은 pa, df 는 건드리지 않으므로 여러 번 불러도 결과가 같다
    p = [[ph[1], ph[0], *ph[2:]] for ph in pa[0]]
    df = df.copy()
    df['phase'] = p
    df = df.iloc[idx_final]
    return df


