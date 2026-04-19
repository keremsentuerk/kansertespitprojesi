import pandas as pd
from sklearn.datasets import load_breast_cancer

"""bu kod satırı ile scikit-learn kütüphanesinden meme kanser veri setini yükledim
verilerimi pandas üzerinden görmek ve analiz etmek için ekstra onu da import ettim
"""


data= load_breast_cancer()
#bu satırda ise data isimli değişkene yükledim veri setini
verilerim = pd.DataFrame(data.data, columns=data.feature_names)
verilerim["target"] = data.target


#verilerde eksik bilgi olmadığı için veri ön işleme aşaması yapmadım
#kategorik verilerin çevrilmesine ihtiyaç olmadığından kod satırı eklemedim

print(verilerim.head())
#verilimi görmek için daha doğrusu ilk 5 sütunu görmek için yazdım

from sklearn.model_selection import train_test_split
#verimi test ve eğitim verisi olarak ayırmak için koduma dahil ettim

X = verilerim.drop("target", axis=1)
#target sütunu hariç tüm hücre özellikleri aldım
y = verilerim["target"]
#verilerimizin iyi huylu mu kötü huylu mu olduğunu gösteren kısım
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
"""
eğitim ve test olarak ikiye böldüm %80 eğitim için %20 ise test için böldüm
train ile iyi-kötü birbirinden ayırmasını ve test ile tahmin yapması için bu kodu kullandım
"""



from sklearn.ensemble import RandomForestClassifier
#random forest modelimi oluşturmak için ekledim

# Modeli oluşturdum bu kod satırımda
benimmodelim = RandomForestClassifier(n_estimators=100, random_state=42)
#100 ağaçlık bi model kurdum

#modelimi randomforest olarak seçtim

benimmodelim.fit(X_train, y_train)

from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
#sonuçları görmek için yukarıdaki kütüphaneleri koduma ekledim

# tahmin için ekledim
y_pred = benimmodelim.predict(X_test)

# modelin doğruluk oranını görmek için bu kodu kullandım
acc = accuracy_score(y_test, y_pred)
print(f"Doğruluk: {acc:.2f}")

# karışıklık matrisi oluşturup doğru yanlış tahmin sayısına bakmak için bu kodu yazdım
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

import seaborn as sns

#karışıklı matrisi görselleştirmek amacıyla ekledim bu kod satırını
labels = ["Kötü Huylu", "İyi Huylu"]
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
plt.xlabel('Tahmin Edilen')
plt.ylabel('Gerçek Değer')
plt.title('Karışıklık Matrisi (Confusion Matrix)')
plt.show()

#roc hesaplaması yapması için bu kod satırı
y_prob = benimmodelim.predict_proba(X_test)[:,1]
roc_auc = roc_auc_score(y_test, y_prob)
print(f"ROC AUC: {roc_auc:.2f}")

#roc çizerek görselleştirmesi için aşağıdaki kodları yazdım
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
plt.plot(fpr, tpr, label=f"ROC curve (area = {roc_auc:.2f})")
plt.plot([0,1], [0,1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Eğrisi")
plt.legend()
plt.show()
