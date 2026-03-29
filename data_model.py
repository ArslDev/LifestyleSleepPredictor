import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

df = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv")



df_drop = df.drop(['Person ID','Occupation','BMI Category','Sleep Disorder'],axis=1,inplace=True)
le = LabelEncoder()
df['Gender'] = le.fit_transform(df['Gender'])
X = df[['Gender','Age','Heart Rate','Stress Level','Physical Activity Level','Daily Steps']]
y = df['Quality of Sleep']
model = LinearRegression()
x_train,x_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
model.fit(x_train,y_train)
gender = float(input("enter your gender(female[0] and male[1]) :: "))
age = float(input("enter your age :: "))
heart_rate = float(input("enter your heart rate :: "))
stress_level = float(input("enter your stress level :: "))
physical_activity_level = float(input("enter your physical activity level (1 to 100) :: "))
dailysteps = float(input("enter your daily steps :: "))
predict_result = model.predict([[gender,age,heart_rate,stress_level,physical_activity_level,dailysteps]])
print(f"According to your health Report So your Quality of Sleep is {predict_result[0]:2f}.")
