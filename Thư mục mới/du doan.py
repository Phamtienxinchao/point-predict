import matplotlib
matplotlib.use('Agg') 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_excel('TRAIN2.xlsx')
X = df.iloc[:, 0].values
Y = df.iloc[:, 1].values
m = len(X)

w = 0.0
b = 0.0
learning_rate = 0.001
epochs = 60

for epoch in range(epochs):

    Y_pred = w * X + b
    loss = (1 / (2 * m)) * np.sum((Y_pred - Y) ** 2)
    
    dw = (1 / m) * np.sum((Y_pred - Y) * X)
    db = (1 / m) * np.sum(Y_pred - Y)
    
    w -= learning_rate * dw
    b -= learning_rate * db

print(f"Trọng số tối ưu sau {epochs} vòng lặp: w = {w:.4f}, b = {b:.4f}")

plt.scatter(X, Y, color='blue', label='Dữ liệu thực tế')
plt.plot(X, w * X + b, color='red', label='Đường hồi quy (Dự đoán)')
plt.xlabel('Điểm giữa kỳ')
ylabel = 'Điểm cuối kỳ'
plt.ylabel(ylabel)
plt.title('Dự đoán điểm thi bằng đồ thị tính toán')
plt.legend()
plt.savefig("bieu_do_ket_qua.png", dpi=300, bbox_inches='tight')
print("Đã xuất biểu đồ thành công! Hãy kiểm tra thư mục của bạn.")