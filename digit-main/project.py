import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
mnist=tf.keras.datasets.mnist
(x_train,y_train),(x_test,y_test)=mnist.load_data()
print(x_train.shape,y_train.shape,x_test.shape,y_test.shape)
plt.figure(figsize=(8, 8))
for i in range(9):
    plt.subplot(3, 3, i + 1)
    plt.imshow(x_train[i], cmap='gray')
    plt.title(f"Label: {y_train[i]}")
    plt.axis('off')
plt.show()
x_train = x_train.astype('float32')[..., np.newaxis] / 255.0
x_test = x_test.astype('float32')[..., np.newaxis] / 255.0
model = tf.keras.models.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),
    tf.keras.layers.Conv2D(32, 3, padding='same', activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(128, 3, padding='same', activation='relu'),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(10, activation='softmax'),
])
model.summary()
model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(),
              metrics=['accuracy'])
model.fit(x_train, y_train, validation_data=(x_test, y_test), batch_size=128, epochs=8)
_, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"MNIST test accuracy: {test_accuracy:.2%}")
import cv2
predictions = []
plt.figure(figsize=(10, 4))

for digit in range(10):
    image_path = f'{digit}.png'
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(
            f"Image '{image_path}' not found in working directory."
        )

    image = cv2.resize(image, (28, 28))
    border = np.concatenate((image[0, :], image[-1, :], image[:, 0], image[:, -1]))
    if np.mean(border) > 127:
        image = np.invert(image)
    image = image.astype('float32') / 255.0
    model_input = image[np.newaxis, ..., np.newaxis]
    probabilities = model.predict(model_input, verbose=0)[0]
    predicted_digit = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_digit])
    predictions.append(predicted_digit)

    plt.subplot(2, 5, digit + 1)
    plt.imshow(image, cmap='gray')
    plt.title(
        f"Actual: {digit}  Predicted: {predicted_digit}\n"
        f"Confidence: {confidence:.1%}"
    )
    plt.axis('off')

plt.tight_layout()
plt.show()

print("Predictions:", predictions)
sample_accuracy = sum(prediction == digit for digit, prediction in enumerate(predictions)) / len(predictions)
print(f"Accuracy on these 10 samples: {sample_accuracy:.0%}")
model.save('digit_recognition_model.keras')
