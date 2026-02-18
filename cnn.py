"""
Problem: Gercek zamanli goruntu isleme ile rakamlari siniflandirma.
    - MNIST veri seti uzerinde CNN egitimi ve modeli kaydetme
    - Kamera araciligiyla kagida yazilmis rakamlari tahmin etme

MNIST: 0-9 arasindaki rakamlardan olusan 10 sinifli goruntu veri seti.
"""
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

# veriyi yukle
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# mnist: siyah uzerine beyaz rakamlar -> tersine cevir (beyaz uzerine siyah)
X_train = 255 - X_train
X_test  = 255 - X_test

# ornekleri gorsellestir
plt.figure(figsize=(9, 3))
for i in range(3):
    plt.subplot(1, 3, i + 1)
    plt.imshow(X_train[i], cmap="gray")
    plt.title(f"Label: {y_train[i]}")
    plt.axis("off")
plt.tight_layout()
plt.show()

# normalizasyon ve yeniden sekillendirme
X_train = X_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
X_test  = X_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

# veri artirma
datagen = ImageDataGenerator(
    rotation_range=10,       # 10 dereceye kadar rastgele dondurme
    width_shift_range=0.1,   # %10 saga-sola kaydirma
    height_shift_range=0.1,  # %10 yukari-asagi kaydirma
    zoom_range=0.1           # %10 yakinlastirma/uzaklastirma
)

# model mimarisi
model = models.Sequential([
    # ozellik cikarma
    layers.Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # siniflandirma
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax"),
])

print(model.summary())

# derleme
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

# egitim
model.fit(
    datagen.flow(X_train, y_train, batch_size=64),
    epochs=10,
    validation_data=(X_test, y_test)
)

# kaydet
model.save("mnist_cnn_v1.h5")
print("Model basariyla kaydedildi.")