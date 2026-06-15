import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
# 1. Load Data and Preprocessing
df = pd.read_csv('house-prices.csv', na_values='null')
print("\nbasic dataset information")
print(df.info())
print("\ndata distribution")
print(df.describe())
print("\nnumber of missing values per column")
print(df.isna().sum())
if df['SqFt'].isna().sum() > 0:
    df['SqFt'] = df['SqFt'].fillna(df['SqFt'].mean())
for col in ['Bedrooms', 'Bathrooms', 'Offers']:
    if df[col].isna().sum() > 0:
        df[col] = df[col].fillna(df[col].median())
Q1 = df['SqFt'].quantile(0.25)
Q3 = df['SqFt'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
df_clean = df[(df['SqFt'] >= lower_bound) & (df['SqFt'] <= upper_bound)].copy()
print(f"\nnumber of rows after remove: {len(df_clean)} (از {len(df)})")
# 2. Visualization
plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
numeric_cols = df_clean.select_dtypes(include=[np.number])
sns.heatmap(numeric_cols.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Heatmap")
plt.subplot(1, 3, 2)
sns.scatterplot(data=df_clean, x='SqFt', y='Price', hue='Neighborhood')
plt.title("Scatterplot: SqFt vs Price")
plt.subplot(1, 3, 3)
sns.regplot(data=df_clean, x='SqFt', y='Price', scatter_kws={'alpha':0.5}, line_kws={'color':'red'})
plt.title("Regplot: SqFt vs Price")
plt.tight_layout()
plt.show()
# 3. Categorical Encoding & Train/Test Split
df_clean['Brick'] = df_clean['Brick'].map({'Yes': 1, 'No': 0})
df_clean = pd.get_dummies(df_clean, columns=['Neighborhood'], drop_first=True, dtype=int)
X = df_clean.drop('Price', axis=1).values
y = df_clean['Price'].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
X_train_mean = np.mean(X_train, axis=0)
X_train_std = np.std(X_train, axis=0)
X_train_norm = (X_train - X_train_mean) / X_train_std
X_test_norm = (X_test - X_train_mean) / X_train_std
# 4. Linear Regression Implementation (From Scratch)
class LinearRegressionGD:
    def __init__(self, learning_rate=0.01, epochs=1000):
        self.lr = learning_rate
        self.epochs = epochs
        self.W = None
        self.b = None
        self.loss_history = []    
    def fit(self, X, y):
        n_samples, n_features = X.shape     
        self.W = np.zeros(n_features)
        self.b = 0      
        for epoch in range(self.epochs):       
            y_pred = np.dot(X, self.W) + self.b      
            mse = np.mean((y_pred - y) ** 2)
            rmse = np.sqrt(mse)
            self.loss_history.append(rmse)
            dW = (1 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (1 / n_samples) * np.sum(y_pred - y) 
            self.W -= self.lr * dW
            self.b -= self.lr * db
            if epoch % 100 == 0:
                print(f"Epoch {epoch} | RMSE Loss: {rmse:.2f}")  
    def predict(self, X):
        return np.dot(X, self.W) + self.b
print("\nstart learnin linear regression")
model = LinearRegressionGD(learning_rate=0.1, epochs=1000)
model.fit(X_train_norm, y_train)
# 5. Evaluation
y_pred_test = model.predict(X_test_norm)
test_rmse = np.sqrt(np.mean((y_pred_test - y_test) ** 2))
print(f"\nfinal result")
print(f"Test RMSE: {test_rmse:.2f}")
plt.figure(figsize=(8, 4))
plt.plot(range(model.epochs), model.loss_history, color='green')
plt.xlabel("Epochs")
plt.ylabel("RMSE Loss")
plt.title("Training Loss Over Epochs")
plt.grid(True)
plt.show()
results_df = pd.DataFrame({'Actual Price': y_test[:5], 'Predicted Price': y_pred_test[:5].round()})
print("\nexample:")
print(results_df)