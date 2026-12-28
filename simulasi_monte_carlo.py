"""Simulasi soal 4.d UAS Matematika Diskrit Terapan.
Perbandingan aturan staf dan kebijakan Dynamic Programming.
"""

import numpy as np

# Urutan cuaca: Cerah (0), Berawan (1), Hujan (2)
P = np.array([[0.7, 0.2, 0.1],
              [0.3, 0.4, 0.3],
              [0.2, 0.3, 0.5]])

PV = [400, 250, 100]
S = [0, 50, 100, 150, 200]
T = 30
N = 10000
SEED = 42


def transisi(s, u, w_besok):
    """Menghitung keseimbangan energi dan biaya satu hari."""
    energi = s + u + PV[w_besok] - 350
    s_baru = min(200, max(0, energi))
    pln_siang = max(0, -energi)
    pv_terbuang = max(0, energi - 200)
    biaya = 1000 * u + 1600 * pln_siang
    return s_baru, biaya, pln_siang, pv_terbuang


def optimasi_dp():
    V = np.zeros((T + 1, 5, 3))
    kebijakan = np.zeros((T + 1, 5, 3), dtype=int)

    for t in range(1, T + 1):
        for i, s in enumerate(S):
            for w in range(3):
                biaya_min = float("inf")

                for u in range(0, 201 - s, 50):
                    # Biaya malam dibayar sebelum cuaca besok diketahui.
                    ekspektasi = 1000 * u
                    for w_besok in range(3):
                        s_baru, _, d, _ = transisi(s, u, w_besok)
                        ekspektasi += P[w, w_besok] * (
                            1600 * d + V[t - 1, s_baru // 50, w_besok]
                        )
                    if ekspektasi < biaya_min - 1e-7:
                        biaya_min = ekspektasi
                        kebijakan[t, i, w] = u

                V[t, i, w] = biaya_min

    return V, kebijakan


def monte_carlo(kebijakan):
    # Kedua kebijakan dinilai pada lintasan cuaca yang sama.
    rng = np.random.default_rng(SEED)
    hasil = np.zeros((N, 2, 3))

    for r in range(N):
        w = 2  # Cuaca awal Hujan
        s_staf = 0
        s_dp = 0

        for t in range(T, 0, -1):
            u_staf = 200 - s_staf if w == 2 else 0
            u_dp = kebijakan[t, s_dp // 50, w]

            w_besok = rng.choice(3, p=P[w])

            s_staf, c1, d1, q1 = transisi(s_staf, u_staf, w_besok)
            s_dp, c2, d2, q2 = transisi(s_dp, u_dp, w_besok)

            hasil[r, 0] += [c1, d1, q1]
            hasil[r, 1] += [c2, d2, q2]

            w = w_besok

    return hasil


def main():
    V, kebijakan = optimasi_dp()
    hasil = monte_carlo(kebijakan)
    rata = hasil.mean(axis=0)
    hemat = rata[0, 0] - rata[1, 0]

    print(f"Horizon: {T} hari; pengulangan: {N}; seed: {SEED}")
    print("Ukuran                 Aturan staf          DP")
    print(f"Biaya (Rp)            {rata[0,0]:12.0f} {rata[1,0]:12.0f}")
    print(f"PLN siang (kWh)       {rata[0,1]:12.4f} {rata[1,1]:12.4f}")
    print(f"PV terbuang (kWh)      {rata[0,2]:12.4f} {rata[1,2]:12.4f}")
    print(f"Penghematan biaya (Rp): {hemat:.0f}")
    print(f"Penghematan (%): {100 * hemat / rata[0,0]:.4f}")
    selisih = hasil[:, 0, 0] - hasil[:, 1, 0]
    galat = 1.96 * selisih.std(ddof=1) / np.sqrt(N)
    print(f"IK 95% selisih biaya: {hemat-galat:.0f} s.d. {hemat+galat:.0f}")


if __name__ == "__main__":
    main()
