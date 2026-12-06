"""The 1D CNN used for the final ErgoNeck model (unchanged from the 2025 training script)."""


def build_cnn(n_features=23):
    from tensorflow import keras
    from tensorflow.keras import layers

    inputs = keras.Input(shape=(n_features, 1))
    x = layers.Conv1D(16, kernel_size=3, activation='relu', padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Conv1D(32, kernel_size=3, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Dropout(0.4)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(32, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(2, activation='softmax')(x)  # [normal, turtle]

    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0002),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


def predict_turtle_prob(model, scaler, X):
    """Probability of 'turtle neck' for raw (unscaled) feature rows."""
    Xs = scaler.transform(X)
    return model.predict(Xs.reshape(len(Xs), Xs.shape[1], 1), verbose=0)[:, 1]
