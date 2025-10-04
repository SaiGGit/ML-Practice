from ucimlrepo import fetch_ucirepo
import pandas as pd
import numpy as np
import tensorflow as tf

iris = fetch_ucirepo(id=53)

X = pd.DataFrame(iris.data.features)
y = pd.DataFrame(iris.data.targets)
data = pd.concat([X, y], axis=1)

data = data.sample(frac=1).reset_index(drop=True)

X = data.iloc[:, :-1]
y = data.iloc[:, -1]


xtrain, ytrain = X[: int(0.6 * (len(X)))], y[: int(0.6 * (len(y)))]
xtest, ytest = X[int(0.6 * (len(X))) :], y[int(0.6 * (len(y))) :]

# Convert to NumPy arrays with correct dtype
xtrain, xtest = np.array(xtrain, dtype=np.float32), np.array(xtest, dtype=np.float32)

xtrain_min = np.min(xtrain, axis=0)
xtrain_max = np.max(xtrain, axis=0)
xtrain_scaled = (xtrain - xtrain_min) / (xtrain_max - xtrain_min)

xtest_min = np.min(xtest, axis=0)
xtest_max = np.max(xtest, axis=0)
xtest_scaled = (xtest - xtest_min) / (xtest_max - xtest_min)

label_mapping = {
    'Iris-setosa': 0,
    'Iris-versicolor': 1,
    'Iris-virginica': 2
}
ytrain = ytrain.map(label_mapping).to_numpy()
ytest = ytest.map(label_mapping).to_numpy()

ytrain_onehot = tf.one_hot(ytrain, depth=3)
ytest_onehot = tf.one_hot(ytest, depth=3)

class NN:
    def __init__(self):
        self.W1 = tf.Variable(tf.random.normal([4, 8], dtype=tf.float32), name="W1")
        self.B1 = tf.Variable(tf.random.normal([8], dtype=tf.float32), name="B1")
        self.W2 = tf.Variable(tf.random.normal([8, 3], dtype=tf.float32), name="W2")
        self.B2 = tf.Variable(tf.random.normal([3], dtype=tf.float32), name="B2")
    
    def __call__(self, X):
        Z1 = tf.add(tf.matmul(X, self.W1), self.B1)
        A1 = tf.nn.relu(Z1)
        Z2 = tf.add(tf.matmul(A1, self.W2), self.B2)
        return tf.nn.softmax(Z2)

model = NN()

loss_object = tf.keras.losses.SparseCategoricalCrossentropy()
optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)


def train_step(X, y):
    with tf.GradientTape() as tape:
        predictions = model(X)
        loss = loss_object(y, predictions)
    gradients = tape.gradient(loss, [model.W1, model.B1, model.W2, model.B2])
    optimizer.apply_gradients(zip(gradients, [model.W1, model.B1, model.W2, model.B2]))
    return loss


def calculate_accuracy(y_true, y_pred):
    correct_predictions = tf.equal(tf.argmax(y_pred, axis=1), y_true)
    accuracy = tf.reduce_mean(tf.cast(correct_predictions, tf.float32))
    return accuracy

epochs = 50
batch_size = 3

train_dataset = tf.data.Dataset.from_tensor_slices((xtrain_scaled, ytrain)).batch(batch_size)
test_dataset = tf.data.Dataset.from_tensor_slices((xtest_scaled, ytest)).batch(batch_size)

for epoch in range(epochs):
    epoch_loss_avg = tf.metrics.Mean()
    epoch_accuracy = tf.metrics.Mean()

    for X_batch, y_batch in train_dataset:
        loss = train_step(X_batch, y_batch)
        epoch_loss_avg.update_state(loss)
        
        predictions = model(X_batch)
        accuracy = calculate_accuracy(y_batch, predictions)
        epoch_accuracy.update_state(accuracy)

    print(f"Epoch {epoch + 1}, Loss: {epoch_loss_avg.result().numpy()}, Accuracy: {epoch_accuracy.result().numpy()}")

test_accuracy = tf.metrics.Mean()

for X_batch, y_batch in test_dataset:
    predictions = model(X_batch)
    accuracy = calculate_accuracy(y_batch, predictions)
    test_accuracy.update_state(accuracy)

print(f"Test Accuracy: {test_accuracy.result().numpy()}")
