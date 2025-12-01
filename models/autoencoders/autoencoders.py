class AutoEncoder:
    def __init__(self, input_dim, latent_dim):
        self.encoder = MLPRegressor(
            learning_rate=0.001,
            activation_function='sigmoid',
            optimizer='sgd',
            hidden_layers=[64, latent_dim],
            epochs=500,
            batch_size=64
        )
        self.decoder = MLPRegressor(
            learning_rate=0.001,
            activation_function='sigmoid',
            optimizer='sgd',
            hidden_layers=[64, input_dim],
            epochs=500,
            batch_size=64
        )

    def fit(self, X):
        print(f"Fitting AutoEncoder with input shape: {X.shape}")
        self.encoder.fit(X, X)
        encoded_data = self.encoder.predict(X)
        print(f"Encoded data shape: {encoded_data.shape}")
        self.decoder.fit(encoded_data, X)
        
    def encode(self, X):
        return self.encoder.predict(X)

    def decode(self, X):
        return self.decoder.predict(X)

    def get_latent(self, X):
        return self.encode(X)

    def reconstruct(self, X):
        encoded = self.encode(X)
        return self.decode(encoded)

    def get_reconstruction_loss(self, X):
        reconstructed = self.reconstruct(X)
        return np.mean((X - reconstructed) ** 2)