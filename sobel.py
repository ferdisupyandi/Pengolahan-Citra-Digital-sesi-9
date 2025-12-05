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
# 2. Operator Sobel
# -------------------------------------------
sobel_x = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
])

sobel_y = np.array([
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1]
])

def convolve_sobel(image, kernel):
    h, w = image.shape
    kh, kw = kernel.shape
    output = np.zeros((h - kh + 1, w - kw + 1))
    
    for i in range(h - kh + 1):
        for j in range(w - kw + 1):
            region = image[i:i+kh, j:j+kw]
            output[i, j] = np.sum(region * kernel)
    return output

# Proses Sobel
gx_s = convolve_sobel(img_gray, sobel_x)
gy_s = convolve_sobel(img_gray, sobel_y)
sobel_edge = np.sqrt(gx_s**2 + gy_s**2)

# -------------------------------------------
# 3. Tampilkan hasil
# -------------------------------------------
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(img_gray, cmap='gray')
plt.title('Citra Grayscale')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(sobel_edge, cmap='gray')
plt.title('Deteksi Tepi - Sobel')
plt.axis('off')

plt.tight_layout()
plt.show()
