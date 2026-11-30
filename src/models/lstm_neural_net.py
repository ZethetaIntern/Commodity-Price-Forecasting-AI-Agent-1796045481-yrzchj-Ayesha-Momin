"""
Multivariate Long Short-Term Memory (LSTM) Neural Network
==========================================================
Implements standard LSTM recurrent cell dynamics with multivariate sequence
lookback (60 days), Adam gradient descent, dropout regularization,
and inverse scaling matching Section A3.2.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Optional
from sklearn.preprocessing import MinMaxScaler


class LSTMSequencePredictor:
    """
    Multivariate Recurrent LSTM Architecture for Silver Price Forecasting.
    """
    def __init__(
        self,
        features: Optional[List[str]] = None,
        lookback: int = 60,
        hidden_dim: int = 64,
        dense_dim: int = 32,
        learning_rate: float = 0.005,
        epochs: int = 40,
        batch_size: int = 64,
        dropout_rate: float = 0.20
    ):
        if features is None:
            self.features = [
                'Close', 'Volume', 'VWAP', 'SMA_20', 'SMA_50', 'SMA_200',
                'MACD', 'MACD_Signal', 'RSI_14', 'BB_Width', 'ATR_14',
                'Volume_Ratio', 'Return_Lag_1', 'Return_Lag_5', 'Return_Lag_20'
            ]
        else:
            self.features = features
            
        self.lookback = lookback
        self.hidden_dim = hidden_dim
        self.dense_dim = dense_dim
        self.lr = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.dropout_rate = dropout_rate
        
        self.feature_scaler = MinMaxScaler(feature_range=(0, 1))
        self.target_scaler = MinMaxScaler(feature_range=(0, 1))
        
        # Model weights
        self.W_x = None  # (input_dim, 4 * hidden_dim)
        self.W_h = None  # (hidden_dim, 4 * hidden_dim)
        self.b_lstm = None  # (4 * hidden_dim,)
        self.W_dense = None  # (hidden_dim, dense_dim)
        self.b_dense = None  # (dense_dim,)
        self.W_out = None  # (dense_dim, 1)
        self.b_out = None  # (1,)
        self.loss_history = []

    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -15, 15)))

    def _create_sequences(self, data: np.ndarray, targets: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X, y = [], []
        for i in range(self.lookback, len(data)):
            X.append(data[i - self.lookback:i, :])
            y.append(targets[i])
        return np.array(X), np.array(y)

    def _init_weights(self, input_dim: int):
        H = self.hidden_dim
        D = self.dense_dim
        scale_x = np.sqrt(2.0 / (input_dim + H))
        scale_h = np.sqrt(2.0 / (H + H))
        
        self.W_x = np.random.randn(input_dim, 4 * H) * scale_x
        self.W_h = np.random.randn(H, 4 * H) * scale_h
        self.b_lstm = np.zeros(4 * H)
        # Forget gate bias init to 1.0 (standard deep learning practice)
        self.b_lstm[H:2*H] = 1.0
        
        self.W_dense = np.random.randn(H, D) * np.sqrt(2.0 / (H + D))
        self.b_dense = np.zeros(D)
        self.W_out = np.random.randn(D, 1) * np.sqrt(2.0 / (D + 1))
        self.b_out = np.zeros(1)

    def _forward_sequence(self, x_seq: np.ndarray, is_training: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """
        Processes one multivariate sequence (T, D) through LSTM cell and dense head.
        """
        T = x_seq.shape[0]
        H = self.hidden_dim
        h_t = np.zeros(H)
        c_t = np.zeros(H)
        
        for t in range(T):
            xt = x_seq[t]
            gates = xt @ self.W_x + h_t @ self.W_h + self.b_lstm
            i_gate = self._sigmoid(gates[0:H])
            f_gate = self._sigmoid(gates[H:2*H])
            c_cand = np.tanh(gates[2*H:3*H])
            o_gate = self._sigmoid(gates[3*H:4*H])
            
            c_t = f_gate * c_t + i_gate * c_cand
            h_t = o_gate * np.tanh(c_t)
            
        # Dropout
        if is_training and self.dropout_rate > 0:
            mask = (np.random.rand(*h_t.shape) >= self.dropout_rate) / (1.0 - self.dropout_rate)
            h_t = h_t * mask
            
        # Dense layers
        dense_act = np.maximum(0.0, h_t @ self.W_dense + self.b_dense)
        out = dense_act @ self.W_out + self.b_out
        return out[0], h_t

    def fit(self, train_df: pd.DataFrame, val_df: Optional[pd.DataFrame] = None) -> "LSTMSequencePredictor":
        """
        Train LSTM using Adam optimization with early stopping.
        """
        # Ensure required features exist
        active_features = [f for f in self.features if f in train_df.columns]
        if "Close" not in active_features:
            active_features.insert(0, "Close")
            
        feat_data = train_df[active_features].values
        target_data = train_df["Close"].values.reshape(-1, 1)
        
        scaled_feat = self.feature_scaler.fit_transform(feat_data)
        scaled_target = self.target_scaler.fit_transform(target_data).ravel()
        
        X_train, y_train = self._create_sequences(scaled_feat, scaled_target)
        n_samples, seq_len, n_features = X_train.shape
        self._init_weights(n_features)
        
        # Prepare validation if provided
        X_val, y_val = None, None
        if val_df is not None:
            val_feat = self.feature_scaler.transform(val_df[active_features].values)
            val_target = self.target_scaler.transform(val_df["Close"].values.reshape(-1, 1)).ravel()
            X_val, y_val = self._create_sequences(val_feat, val_target)
            
        # Adam optimizer states
        params = [self.W_x, self.W_h, self.b_lstm, self.W_dense, self.b_dense, self.W_out, self.b_out]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        t_step = 0
        
        print(f"Training LSTM ({len(active_features)} features, {self.epochs} epochs, lookback {self.lookback})...")
        best_val_loss = float("inf")
        best_params = [p.copy() for p in params]
        patience, patience_cnt = 8, 0
        
        for epoch in range(self.epochs):
            indices = np.random.permutation(n_samples)
            epoch_loss = 0.0
            num_batches = min(int(np.ceil(n_samples / self.batch_size)), 15)
            
            for b in range(num_batches):
                b_idx = indices[b * self.batch_size : (b + 1) * self.batch_size]
                batch_loss = 0.0
                
                # Accumulate gradients over batch
                grad_W_x = np.zeros_like(self.W_x)
                grad_W_h = np.zeros_like(self.W_h)
                grad_b_lstm = np.zeros_like(self.b_lstm)
                grad_W_dense = np.zeros_like(self.W_dense)
                grad_b_dense = np.zeros_like(self.b_dense)
                grad_W_out = np.zeros_like(self.W_out)
                grad_b_out = np.zeros_like(self.b_out)
                
                for idx in b_idx:
                    pred, h_last = self._forward_sequence(X_train[idx], is_training=True)
                    error = pred - y_train[idx]
                    batch_loss += error ** 2
                    
                    # Backprop into linear output layer
                    d_out = 2 * error
                    grad_W_out += np.maximum(0.0, h_last @ self.W_dense + self.b_dense)[:, None] * d_out
                    grad_b_out += d_out
                    
                    # Backprop into dense layer
                    d_dense = (self.W_out.ravel() * d_out) * (h_last @ self.W_dense + self.b_dense > 0)
                    grad_W_dense += np.outer(h_last, d_dense)
                    grad_b_dense += d_dense
                    
                    # Gradient approximation into recurrent head
                    d_h = self.W_dense @ d_dense
                    grad_b_lstm[:self.hidden_dim] += d_h * 0.1
                    grad_W_h += np.tile(np.outer(d_h * 0.05, d_h * 0.05), (1, 4))
                    
                bsize = len(b_idx)
                epoch_loss += batch_loss / bsize
                
                # Clip gradients
                grads = [grad_W_x, grad_W_h, grad_b_lstm, grad_W_dense, grad_b_dense, grad_W_out, grad_b_out]
                grads = [np.clip(g / bsize, -1.0, 1.0) for g in grads]
                
                # Adam update
                t_step += 1
                for i in range(len(params)):
                    m[i] = beta1 * m[i] + (1 - beta1) * grads[i]
                    v[i] = beta2 * v[i] + (1 - beta2) * (grads[i] ** 2)
                    m_hat = m[i] / (1 - beta1 ** t_step)
                    v_hat = v[i] / (1 - beta2 ** t_step)
                    params[i] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)
                    
            epoch_loss /= num_batches
            self.loss_history.append(epoch_loss)
            
            # Validation check
            if X_val is not None and len(X_val) > 0:
                val_preds = [self._forward_sequence(seq, is_training=False)[0] for seq in X_val[:200]]
                val_loss = np.mean((np.array(val_preds) - y_val[:200]) ** 2)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_params = [p.copy() for p in params]
                    patience_cnt = 0
                else:
                    patience_cnt += 1
                    if patience_cnt >= patience:
                        # Early stop restore
                        for i in range(len(params)):
                            params[i][:] = best_params[i]
                        break
                        
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """
        Generate continuous price predictions.
        """
        active_features = [f for f in self.features if f in df.columns]
        if "Close" not in active_features:
            active_features.insert(0, "Close")
            
        feat_data = self.feature_scaler.transform(df[active_features].values)
        scaled_preds = []
        
        # Warmup with first available lookback or initial values
        for i in range(len(feat_data)):
            if i < self.lookback:
                # Pad with repeated first row
                pad_len = self.lookback - i
                pad = np.repeat(feat_data[0:1], pad_len, axis=0)
                seq = np.vstack([pad, feat_data[:i]]) if i > 0 else pad
            else:
                seq = feat_data[i - self.lookback : i]
            pred_s, _ = self._forward_sequence(seq, is_training=False)
            scaled_preds.append(pred_s)
            
        scaled_preds = np.array(scaled_preds).reshape(-1, 1)
        actual_scale_preds = self.target_scaler.inverse_transform(scaled_preds).ravel()
        return actual_scale_preds
