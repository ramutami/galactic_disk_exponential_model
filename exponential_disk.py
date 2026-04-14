import numpy as np
import matplotlib.pyplot as plt
from scipy.special import i0e, i1e, k0e, k1e

"""
指数円盤モデル

v^2=2*G*(M_d/R_d)*(y^2)*(I0K0-I1K1)

・記事と若干係数が異なるのは銀河質量M_dを入れている為。
・M_dは積分により求まる。

"""

# 銀河円盤のパラメータ
# 天の川銀河のM_dとR_dについて述べている文献があったのでそちらを参考にしている。（https://arxiv.org/pdf/1309.0809）
M_d = 4.6e10   # Msun単位
R_d = 2.15     # kpc単位

# 重力定数: kpc (km/s)^2 / Msun
G = 4.30091e-6


def v_exp_disk(R, M_d, R_d):
    """
    薄い指数円盤の回転速度 v_c(R) [km/s] を返す

    R : 半径 [kpc]
    M_d : 円盤の全質量 [Msun]
    R_d : スケール長 [kpc]

    """

    y = R / (2.0 * R_d)
    F = i0e(y) * k0e(y) - i1e(y) * k1e(y)

    """
    ・i0e,i1e,k0e,k1eは厳密には変形ベッセル関数とは違うが、今回の問題の形においては問題ないらしい。（pythonはあまり詳しくないのでAIに頼ってしまっている部分はある。）

    i0e(y)*k0e(y) = I0(y)K0(y), 
    i1e(y)*k1e(y) = I1(y)K1(y)

    """

    v2 = (2.0 * G * M_d / R_d) * y**2 * F
    v = np.sqrt(np.maximum(v2, 0.0))

    return  v



R = np.linspace(1.0e-4, 80.0, 600)
v = v_exp_disk(R, M_d, R_d)

idx_peak = np.argmax(v)
R_peak = R[idx_peak]
v_peak = v[idx_peak]

print(f"R_peak = {R_peak} kpc")
print(f"R_peak/R_d = {R_peak/R_d}")
print(f"v_peak = {v_peak} km/s")


plt.figure(figsize=(7, 4.5))
plt.plot(R, v, label="Exponential Disk Model",color="black")



plt.xlabel("R [kpc]")
plt.ylabel(r"$v_c(R)$ [km s$^{-1}$]")
plt.title("")
plt.grid(True, alpha=0.3)
plt.legend()
plt.savefig("./report_short/rotation_curve.png")
