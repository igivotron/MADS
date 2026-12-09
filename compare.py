import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

file0 = "img0_bw10.csv"
file1 = "img0_bw10_Rp1k.csv"
file2 = "img0_bw10_Rp10k.csv"
file3 = "img0_bw10_Rp100k.csv"
file4 = "img0_bw10_Rp1Meg.csv"

data0 = pd.read_csv(file0)
data1 = pd.read_csv(file1)
data2 = pd.read_csv(file2)
data3 = pd.read_csv(file3)
data4 = pd.read_csv(file4)

def compute_error(data):
    int0 = data["intensity_initial"]
    I0 = data["I_initial_uA"]
    int1 = data["intensity_final"]
    I1 = data["I_final_uA"]
    return I1 - I0, int1 - int0

def to_img(df, col):
    n, m, c = df["i"].max() + 1, df["j"].max() + 1, df["c"].max() + 1
    a = df[col].to_numpy().reshape(n, m, c)          # rows are ordered i, j, c
    a = a.squeeze(-1) if c == 1 else a               # (n, m) or (n, m, 3)
    return np.swapaxes(a, 0, 1) if m == 1 else a     # n x 1 column -> 1 x n row


def plot_img(data, fname="reconstruction.pdf"):
    """data = {label: DataFrame}; the first entry also provides the original image."""
    labels = list(data)
    rows = [to_img(data[labels[0]], "intensity_initial")]
    rows += [to_img(df, "intensity_final") for df in data.values()]
    both = np.concatenate(rows, axis=0)              # (1 + len(data)) rows
    h = rows[0].shape[0]                             # height of one image

    fig, ax = plt.subplots(figsize=(8, 0.6 * len(rows) + 0.8))
    ax.imshow(both, cmap="gray", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks([h * (k + 0.5) - 0.5 for k in range(len(rows))])
    ax.set_yticklabels(["Originale"] + labels)
    ax.set_xticks([])
    for k in range(1, len(rows)):
        ax.axhline(h * k - 0.5, color="w", lw=2)     # separators
    plt.tight_layout()
    plt.savefig(fname)
    plt.show()

datas = {"Rp=inf": data0, "Rp=1Meg": data4, "Rp=100k": data3,"Rp=10k": data2, "Rp=1k": data1}
plot_img(datas)

err_I0, err_int0 = compute_error(data0)
err_I1, err_int1 = compute_error(data1)
err_I2, err_int2 = compute_error(data2)
err_I3, err_int3 = compute_error(data3)
err_I4, err_int4 = compute_error(data4)

plt.figure()
plt.plot(data1["I_initial_uA"], err_int1, label="Rp = 1k ohms")
plt.plot(data2["I_initial_uA"], err_int2, label="Rp = 10k ohms")
plt.plot(data3["I_initial_uA"], err_int3, label="Rp = 100k ohms")
plt.plot(data4["I_initial_uA"], err_int4, label="Rp = 1Meg ohms")
plt.plot(data0["I_initial_uA"], err_int0, label="Rp = inf")

plt.xlabel("Initial Intensity")
plt.ylabel("Error")
plt.legend()
plt.grid()
plt.savefig("errorIntRp.pdf")
plt.show()