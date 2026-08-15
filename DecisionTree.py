import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
import matplotlib.pyplot as plt
import numpy as np

# 1. Datasetin ilkin nezerden kecirilmesi
data = pd.read_excel("medical_insurance_500.xlsx")
print("Melumatin ilk 10 setri:", data.head(10))
print("Melumatin son 10 setri:", data.tail(10))
print("Cedvelin olcusu (setir, sutun):", data.shape)
print("Movcud sutunlarin siyahisi:", data.columns.tolist())
print("Her sutunun data tipi:", data.dtypes)
print("Temel statistik xulase:", data.describe())
print("Her sutunda bos (NaN) deyerlerin sayi:", data.isnull().sum())
print("Dublikat setirlerin umumi sayi:", data.duplicated().sum())

# 2. Bos deyerlerin doldurulmasi ve dublikatlarin silinmesi
for column in data.columns:
    if data[column].dtype in ['int64', 'float64']:
        data[column] = data[column].fillna(data[column].median())
    else:
        data[column] = data[column].fillna(data[column].mode()[0])

data = data.drop_duplicates()

# 3. Feature ve target ayrilmasi + kodlasdirma
features = data.drop('InsuranceCost_AZN', axis=1)
target = data['InsuranceCost_AZN']

categorical_columns = ['Smoker', 'ChronicDisease']
numeric_columns = ['Age', 'Height_cm', 'Weight_kg', 'BMI', 'ExercisePerWeek']

col_transformer = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', numeric_columns),
        ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_columns)
    ]
)

features_ready = col_transformer.fit_transform(features)
feature_labels = numeric_columns + list(col_transformer.named_transformers_['cat'].get_feature_names_out(categorical_columns))

# 4. Train/test bolunmesi
X_tr, X_te, y_tr, y_te = train_test_split(features_ready, target, test_size=0.2, random_state=42)

# 5. Decision Tree modelinin qurulmasi
dt_model = DecisionTreeRegressor(criterion='squared_error', max_depth=5, min_samples_split=4, min_samples_leaf=2, random_state=42)
dt_model.fit(X_tr, y_tr)
dt_predictions = dt_model.predict(X_te)

# 6. Decision Tree ucun qiymetlendirme metrikleri
dt_mae = mean_absolute_error(y_te, dt_predictions)
dt_mse = mean_squared_error(y_te, dt_predictions)
dt_rmse = np.sqrt(dt_mse)
dt_r2 = r2_score(y_te, dt_predictions)
print(f"Ortalama Mutleq Xeta (MAE): {dt_mae:.2f}\nOrtalama Kvadrat Xeta (MSE): {dt_mse:.2f}\nKok Ortalama Kvadrat Xeta (RMSE): {dt_rmse:.2f}\nR² Emsali: {dt_r2:.2f}")

# 7. Random Forest modelinin qurulmasi
rf_model = RandomForestRegressor(n_estimators=100, max_depth=8, min_samples_split=4, min_samples_leaf=2, max_features='sqrt', random_state=42)
rf_model.fit(X_tr, y_tr)
rf_predictions = rf_model.predict(X_te)

# 8. Random Forest ucun qiymetlendirme metrikleri
rf_mae = mean_absolute_error(y_te, rf_predictions)
rf_mse = mean_squared_error(y_te, rf_predictions)
rf_rmse = np.sqrt(rf_mse)
rf_r2 = r2_score(y_te, rf_predictions)
print(f"Ortalama Mutleq Xeta (MAE): {rf_mae:.2f}\nOrtalama Kvadrat Xeta (MSE): {rf_mse:.2f}\nKok Ortalama Kvadrat Xeta (RMSE): {rf_rmse:.2f}\nR² Emsali: {rf_r2:.2f}")

# 10. Feature importance analizi
importance_series = pd.Series(rf_model.feature_importances_, index=feature_labels).sort_values(ascending=False)
print("Her bir feature-un ehemiyyet deyeri:", importance_series)
print("Ehemiyyetine gore ilk 3 feature:", importance_series.head(3).index.tolist())
print("Netice uzerinde tesiri en az olan feature:", importance_series.tail(1).index.tolist())

plt.figure(figsize=(10, 6))
importance_series.sort_values(ascending=True).plot(kind="barh", color="teal")
plt.title("Random Forest Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.tight_layout()
# plt.show()

# 11. Yeni musteri ucun proqnoz
new_client = pd.DataFrame({
    "Age": [30],
    "Height_cm": [175],
    "Weight_kg": [70],
    "BMI": [22.8],
    "Smoker": ["No"],
    "ExercisePerWeek": [3],
    "ChronicDisease": ["No"]
})

new_client_ready = col_transformer.transform(new_client)
predicted_cost = rf_model.predict(new_client_ready)[0]
print("RF modeline gore yeni musteri ucun proqnoz edilen illik sigorta xerci: ", predicted_cost, "AZN")