import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import xgboost as xgb

# 데이터 로딩
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
full = pd.concat([train, test], sort=False).reset_index(drop=True)

full['Title'] = full['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
full['Title'] = full['Title'].replace(['Lady','Countess','Capt','Col','Don','Dr','Major','Rev','Sir','Jonkheer','Dona'], 'Rare')
full['Title'] = full['Title'].replace({'Mlle': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs'})
title_map = {'Mr': 0, 'Miss': 1, 'Mrs': 2, 'Master': 3, 'Rare': 4}
full['Title'] = full['Title'].map(title_map).fillna(4)

full['Sex'] = full['Sex'].map({'male': 0, 'female': 1})
full['Embarked'] = full['Embarked'].fillna('S')
full['Embarked'] = full['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})

full['Fare'] = full['Fare'].fillna(full['Fare'].median())
full['Age'] = full.groupby('Title')['Age'].transform(lambda x: x.fillna(x.median()))

full['FamilySize'] = full['SibSp'] + full['Parch'] + 1
full['IsAlone'] = 0
full.loc[full['FamilySize'] == 1, 'IsAlone'] = 1

full['TicketPrefix'] = full['Ticket'].apply(lambda x: x.split()[0] if not x.isdigit() else 'NONE')
full['TicketPrefix'] = LabelEncoder().fit_transform(full['TicketPrefix'])

drop_cols = ['Name', 'Ticket', 'Cabin', 'PassengerId']
full = full.drop(columns=drop_cols)

# train, test 나누기
train_cleaned = full[:len(train)]
test_cleaned = full[len(train):]
X = train_cleaned.drop(columns=['Survived'])
y = train_cleaned['Survived']
X_test = test_cleaned.drop(columns=['Survived'])

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = []

for train_index, valid_index in skf.split(X, y):
    X_train, X_valid = X.iloc[train_index], X.iloc[valid_index]
    y_train, y_valid = y.iloc[train_index], y.iloc[valid_index]

    model = xgb.XGBClassifier(
        use_label_encoder=False,
        eval_metric='logloss',
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42
    )

    model.fit(X_train, y_train)
    preds = model.predict(X_valid)
    score = accuracy_score(y_valid, preds)
    cv_scores.append(score)

print("✅ Cross-validation scores:", cv_scores)
print("📊 Average CV score:", np.mean(cv_scores))

final_model = xgb.XGBClassifier(
    use_label_encoder=False,
    eval_metric='logloss',
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    random_state=42
)
final_model.fit(X, y)
final_preds = final_model.predict(X_test)

# 제출 파일 생성
submission = pd.DataFrame({
    'PassengerId': test['PassengerId'],
    'Survived': final_preds
})
submission.to_csv("submission_refactored.csv", index=False)
print("📁 Final submission created as submission_refactored.csv")

