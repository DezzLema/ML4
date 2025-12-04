import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Perceptron
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Загрузка данных EEG с правильным пропуском заголовочных строк
df = pd.read_csv("EEG Eye State.arff", sep=",", header=None,
                 names=['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2',
                        'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4', 'eyeDetection'],
                 engine='python', skiprows=19, na_values='?')

# Проверяем наличие пропущенных значений
print("Пропущенные значения в данных:")
print(df.isnull().sum())

# Преобразуем все числовые колонки к float
for column in df.columns:
    df[column] = pd.to_numeric(df[column], errors='coerce')

# Заполняем пропущенные значения
for column in df.columns:
    if df[column].dtype in [np.float64, np.int64]:
        df[column] = df[column].fillna(df[column].median())

# Разделяем данные
train_df, temp_df = train_test_split(df, test_size=0.3, random_state=42,
                                    stratify=df['eyeDetection'])
vald_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42,
                                   stratify=temp_df['eyeDetection'])

print(f"Размер обучающей выборки: {len(train_df)}")
print(f"Размер валидационной выборки: {len(vald_df)}")
print(f"Размер тестовой выборки: {len(test_df)}")

# Подготовка фичей и таргетов
Y_train = train_df["eyeDetection"]
X_train = train_df.drop(columns=["eyeDetection"])

Y_vald = vald_df["eyeDetection"]
X_vald = vald_df.drop(columns=["eyeDetection"])

Y_test = test_df["eyeDetection"]
X_test = test_df.drop(columns=["eyeDetection"])

# МАСШТАБИРОВАНИЕ ПРИЗНАКОВ
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_vald_scaled = scaler.transform(X_vald)
X_test_scaled = scaler.transform(X_test)

print(f"\nМасштабирование завершено")

# БАЗОВЫЕ МОДЕЛИ
print("\n" + "="*50)
print("БАЗОВЫЕ МОДЕЛИ")
print("="*50)

modo = Perceptron(random_state=42)
modt = MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42)

modo.fit(X_train_scaled, Y_train)
modt.fit(X_train_scaled, Y_train)

# Предсказания базовых моделей
y_testo_pred = modo.predict(X_test_scaled)
y_testt_pred = modt.predict(X_test_scaled)

as_testo = accuracy_score(Y_test, y_testo_pred)
as_testt = accuracy_score(Y_test, y_testt_pred)

print(f"Perceptron базовая: {as_testo:.4f}")
print(f"MLPClassifier базовая: {as_testt:.4f}")

# ЭКСПЕРИМЕНТЫ С ГИПЕРПАРАМЕТРАМИ
print("\n" + "="*50)
print("ЭКСПЕРИМЕНТЫ С ГИПЕРПАРАМЕТРАМИ")
print("="*50)

# 1. Perceptron - learning rates (ИСПРАВЛЕНО: используем масштабированные данные)
learn_rates = [0.0001, 0.001, 0.01, 0.1, 0.5, 1.0]
prc_val_acc = []
prc_train_acc = []

for i, lr in enumerate(learn_rates, 1):
    print(f"\n{i}. Learning rate = {lr}")

    perceptron = Perceptron(eta0=lr, random_state=42, max_iter=1000)
    perceptron.fit(X_train_scaled, Y_train)  # Используем масштабированные данные!

    y_train_pred = perceptron.predict(X_train_scaled)
    y_val_pred = perceptron.predict(X_vald_scaled)

    train_acc = accuracy_score(Y_train, y_train_pred)
    val_acc = accuracy_score(Y_vald, y_val_pred)

    prc_train_acc.append(train_acc)
    prc_val_acc.append(val_acc)

    print(f" Train Accuracy: {train_acc:.4f}")
    print(f" Validation Accuracy: {val_acc:.4f}")

best_lr_idx = np.argmax(prc_val_acc)
best_lr = learn_rates[best_lr_idx]
print(f"\n Best learning rate: {best_lr}")
print(f" Validation Accuracy: {prc_val_acc[best_lr_idx]:.4f}")

# 2. MLP - alpha (ИСПРАВЛЕНО: используем масштабированные данные)
alphas = [0.00001, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]
mlp_alpha_val_acc = []
mlp_alpha_train_acc = []
train_times = []

for i, alpha in enumerate(alphas, 1):
    print(f"\n{i}. Alpha = {alpha}")

    mlp = MLPClassifier(alpha=alpha, random_state=42, max_iter=1000, hidden_layer_sizes=(100,))

    start_time = time.time()
    mlp.fit(X_train_scaled, Y_train)  # Используем масштабированные данные!
    training_time = time.time() - start_time

    y_train_pred = mlp.predict(X_train_scaled)
    y_val_pred = mlp.predict(X_vald_scaled)

    train_acc = accuracy_score(Y_train, y_train_pred)
    val_acc = accuracy_score(Y_vald, y_val_pred)

    mlp_alpha_train_acc.append(train_acc)
    mlp_alpha_val_acc.append(val_acc)
    train_times.append(training_time)

    print(f" Train Accuracy: {train_acc:.4f}")
    print(f" Validation Accuracy: {val_acc:.4f}")
    print(f" Время обучения: {training_time:.2f} сек")

best_alpha_idx = np.argmax(mlp_alpha_val_acc)
best_alpha = alphas[best_alpha_idx]
print(f"\n Best alpha: {best_alpha}")
print(f" Validation Accuracy: {mlp_alpha_val_acc[best_alpha_idx]:.4f}")

# 3. MLP - solvers (ИСПРАВЛЕНО: используем масштабированные данные)
solvers = ['lbfgs', 'sgd', 'adam']
mlp_solv_val_acc = []
mlp_solv_train_ac = []
solver_train_times = []

for i, solver in enumerate(solvers, 1):
    print(f"\n{i}. Solver = {solver}")

    mlp = MLPClassifier(solver=solver, random_state=42, max_iter=1000, hidden_layer_sizes=(100,))

    start_time = time.time()
    mlp.fit(X_train_scaled, Y_train)  # Используем масштабированные данные!
    train_time = time.time() - start_time

    y_train_pred = mlp.predict(X_train_scaled)
    y_val_pred = mlp.predict(X_vald_scaled)

    train_acc = accuracy_score(Y_train, y_train_pred)
    val_acc = accuracy_score(Y_vald, y_val_pred)

    mlp_solv_train_ac.append(train_acc)
    mlp_solv_val_acc.append(val_acc)
    solver_train_times.append(train_time)

    print(f" Train Accuracy: {train_acc:.4f}")
    print(f" Validation Accuracy: {val_acc:.4f}")
    print(f" Время обучения: {train_time:.2f} сек")

best_solver_idx = np.argmax(mlp_solv_val_acc)
best_solver = solvers[best_solver_idx]
print(f"\n Best solver: {best_solver}")
print(f" Validation Accuracy: {mlp_solv_val_acc[best_solver_idx]:.4f}")

# ФИНАЛЬНЫЕ ОПТИМИЗИРОВАННЫЕ МОДЕЛИ
print("\n" + "="*50)
print("ФИНАЛЬНЫЕ ОПТИМИЗИРОВАННЫЕ МОДЕЛИ")
print("="*50)

# Обучаем финальные модели на масштабированных данных
fin_prc = Perceptron(eta0=best_lr, random_state=42, max_iter=1000)
fin_mlp = MLPClassifier(alpha=best_alpha, solver=best_solver, random_state=42,
                       max_iter=1000, hidden_layer_sizes=(100,))

fin_prc.fit(X_train_scaled, Y_train)
fin_mlp.fit(X_train_scaled, Y_train)

# Предсказания на тестовой выборке
y_test_fin_prc = fin_prc.predict(X_test_scaled)
y_test_fin_mlp = fin_mlp.predict(X_test_scaled)

# Сравнение accuracy
fin_prc_test_acc = accuracy_score(Y_test, y_test_fin_prc)
fin_mlp_test_acc = accuracy_score(Y_test, y_test_fin_mlp)

print(f""" 
Perceptron:
 Базовая модель: {as_testo:.4f}
 Оптимизированная: {fin_prc_test_acc:.4f}
 Улучшение: {fin_prc_test_acc - as_testo:.4f}

MLPClassifier:
 Базовая модель: {as_testt:.4f}
 Оптимизированная: {fin_mlp_test_acc:.4f}
 Улучшение: {fin_mlp_test_acc - as_testt:.4f}""")

# ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ
models = ['Perceptron Base', 'Perceptron Opt', 'MLP Base', 'MLP Opt']
accuracies = [as_testo, fin_prc_test_acc, as_testt, fin_mlp_test_acc]

plt.figure(figsize=(10, 6))
colors = ['lightblue', 'blue', 'lightcoral', 'red']
bars = plt.bar(models, accuracies, color=colors, alpha=0.8)

plt.ylabel('Test Accuracy')
plt.title('Сравнение базовых и оптимизированных моделей\nна тестовой выборке')
plt.ylim(0, 1)
plt.grid(True, alpha=0.3)

for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
            f'{acc:.4f}', ha='center', va='bottom', fontsize=11)

plt.tight_layout()
plt.show()