import imageio.v2 as imageio
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------
# 1. Load gambar grayscale
# -------------------------------------------
img = imageio.imread("foto.jpg")
if img.ndim == 3:
    img_gray = np.dot(img[..., :3], [0.299, 0.587, 0.114])
else:
    img_gray = img.astype(float)

# -------------------------------------------
# 2. Operator Roberts
# -------------------------------------------
roberts_x = np.array([[1, 0],
[0, -1]])

roberts_y = np.array([[0, 1],
[-1, 0]])

def convolve(image, kernel):
    h, w = image.shape
    kh, kw = kernel.shape
    output = np.zeros((h - kh + 1, w - kw + 1))

    for i in range(h - kh + 1):
        for j in range(w - kw + 1):
            region = image[i:i+kh, j:j+kw]
            output[i, j] = np.sum(region * kernel)

    return output

# Proses Roberts
gx_r = convolve(img_gray, roberts_x)
gy_r = convolve(img_gray, roberts_y)
roberts_edge = np.sqrt(gx_r**2 + gy_r**2)

# -------------------------------------------
# 3. Tampilkan hasil
# -------------------------------------------
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(img_gray, cmap='gray')
plt.title('Citra Grayscale')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(roberts_edge, cmap='gray')
plt.title('Deteksi Tepi - Roberts')
plt.axis('off')

plt.tight_layout()
plt.show()
