import streamlit as st
import pandas as pd
import numpy as np
import re
import io
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from sklearn.base import clone
import matplotlib.pyplot as plt

st.set_page_config(page_title="TextLab | Machine Learning Experiment Studio", page_icon="🧪", layout="wide")
st.title("🧪 TextLab")
st.caption("Machine Learning Experiment Studio · Clasificación supervisada de textos")

if "experiments" not in st.session_state: st.session_state.experiments = []
if "models" not in st.session_state: st.session_state.models = {}

with st.sidebar:
    st.header("Configuración")
    uploaded = st.file_uploader("Carga un dataset CSV", type=["csv"])
    st.caption("El CSV debe contener una columna con texto y otra con etiquetas.")

if uploaded is None:
    st.info("Carga un CSV para comenzar. También puedes probar con el archivo de ejemplo `sample_data.csv` que viene en el proyecto.")
    st.stop()

try:
    df = pd.read_csv(uploaded)
except Exception as e:
    st.error(f"No se pudo leer el CSV: {e}")
    st.stop()
if df.empty or len(df.columns) < 2:
    st.error("El archivo debe tener al menos dos columnas y filas de datos.")
    st.stop()

st.subheader("1. Dataset")
c1,c2,c3 = st.columns(3)
c1.metric("Registros", f"{len(df):,}")
c2.metric("Columnas", len(df.columns))
c3.metric("Duplicados", int(df.duplicated().sum()))
with st.expander("Vista previa", expanded=True): st.dataframe(df.head(20), use_container_width=True)
text_col = st.selectbox("Columna de texto", df.columns, index=0)
label_col = st.selectbox("Columna de etiqueta (clase)", df.columns, index=1 if len(df.columns)>1 else 0)
if text_col == label_col: st.warning("Selecciona columnas distintas para texto y etiqueta.")
else:
    missing = df[[text_col,label_col]].isna().any(axis=1).sum()
    clean = df[[text_col,label_col]].dropna().copy()
    clean[text_col] = clean[text_col].astype(str)
    clean[label_col] = clean[label_col].astype(str)
    dup = clean.duplicated(subset=[text_col,label_col]).sum()
    st.write(f"Registros con campos faltantes en las columnas seleccionadas: **{missing}** · Duplicados texto/etiqueta: **{dup}**")
    st.subheader("Distribución de clases")
    counts = clean[label_col].value_counts()
    st.bar_chart(counts)
    st.write(counts.to_frame("Cantidad"))

    st.subheader("2. Extracción de características")
    feature_mode = st.selectbox("Tipo de características", ["N-gramas de palabras", "N-gramas de caracteres"])
    ngram = st.selectbox("N-gramas", ["Unigramas (1)", "Bigramas (2)", "Trigramas (3)", "Unigramas y bigramas (1–2)"])
    nmap = {"Unigramas (1)":(1,1), "Bigramas (2)":(2,2), "Trigramas (3)":(3,3), "Unigramas y bigramas (1–2)":(1,2)}
    nmin,nmax = nmap[ngram]
    representation = st.selectbox("Representación", ["TF-IDF", "Frecuencia", "Binaria"])
    remove_stop = st.checkbox("Eliminar stopwords comunes en español", value=False)
    train_pct = st.slider("Porcentaje para entrenamiento", 50, 90, 80, 5)

    st.subheader("3. Configuración del modelo")
    model_name = st.selectbox("Clasificador", ["Regresión logística", "SVM", "Random Forest", "Naive Bayes"])
    cv_choice = st.selectbox("Validación cruzada estratificada", ["Sin CV", "3 folds", "5 folds", "10 folds"])
    cv_n = None if cv_choice == "Sin CV" else int(cv_choice.split()[0])
    if model_name == "Regresión logística":
        penalty = st.selectbox("Regularización", ["L2", "L1"])
        C = st.number_input("Parámetro C", min_value=0.01, max_value=100.0, value=1.0, step=0.1)
        estimator = LogisticRegression(max_iter=2000, C=C, penalty=penalty.lower(), solver="liblinear")
    elif model_name == "SVM":
        C = st.number_input("Parámetro C", min_value=0.01, max_value=100.0, value=1.0, step=0.1)
        estimator = LinearSVC(C=C)
    elif model_name == "Random Forest":
        trees = st.slider("Número de árboles", 50, 500, 200, 50)
        estimator = RandomForestClassifier(n_estimators=trees, random_state=42, n_jobs=-1)
    else:
        alpha = st.number_input("Alpha (suavizado)", min_value=0.01, max_value=10.0, value=1.0, step=0.1)
        estimator = MultinomialNB(alpha=alpha)

    def make_vectorizer():
        analyzer = "word" if feature_mode == "N-gramas de palabras" else "char"
        stop_words = "spanish" if remove_stop and analyzer == "word" else None
        if representation == "TF-IDF":
            return TfidfVectorizer(ngram_range=(nmin,nmax), analyzer=analyzer, stop_words=stop_words, max_features=30000)
        return CountVectorizer(ngram_range=(nmin,nmax), analyzer=analyzer, stop_words=stop_words, binary=(representation == "Binaria"), max_features=30000)

    if st.button("🚀 Entrenar modelo", type="primary", use_container_width=True):
        if clean[label_col].nunique() < 2:
            st.error("El dataset necesita al menos dos clases distintas.")
        else:
            X = clean[text_col].astype(str); y = clean[label_col]
            try:
                X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=1-train_pct/100,random_state=42,stratify=y)
            except ValueError as e:
                st.error(f"No se pudo crear una división estratificada. Revisa la cantidad de ejemplos por clase. Detalle: {e}")
                st.stop()
            pipe = Pipeline([("vectorizer", make_vectorizer()), ("classifier", clone(estimator))])
            pipe.fit(X_train,y_train)
            y_pred = pipe.predict(X_test)
            acc = accuracy_score(y_test,y_pred)
            p,r,f,_ = precision_recall_fscore_support(y_test,y_pred,average="macro",zero_division=0)
            report = classification_report(y_test,y_pred,output_dict=True,zero_division=0)
            classes = list(pipe.classes_)
            cm = confusion_matrix(y_test,y_pred,labels=classes)
            cv_result = None
            if cv_n:
                min_class = y.value_counts().min()
                if min_class < cv_n:
                    st.warning(f"CV omitida: la clase menos frecuente tiene {min_class} ejemplos, menos que {cv_n} folds.")
                else:
                    cv_pipe = Pipeline([("vectorizer", make_vectorizer()), ("classifier", clone(estimator))])
                    scores = cross_validate(cv_pipe, X, y, cv=StratifiedKFold(n_splits=cv_n,shuffle=True,random_state=42), scoring=["accuracy","f1_macro"], n_jobs=None)
                    cv_result = {"accuracy_mean":scores["test_accuracy"].mean(),"accuracy_std":scores["test_accuracy"].std(),"f1_mean":scores["test_f1_macro"].mean(),"f1_std":scores["test_f1_macro"].std(),"folds":scores["test_accuracy"].tolist()}
            exp_id = f"EXP-{len(st.session_state.experiments)+1:02d}"
            record = {"id":exp_id,"model":model_name,"features":feature_mode+" · "+ngram+" · "+representation,"accuracy":acc,"precision_macro":p,"recall_macro":r,"f1_macro":f,"report":report,"confusion":cm,"classes":classes,"cv":cv_result,"test_texts":list(X_test),"test_labels":list(y_test),"test_preds":list(y_pred)}
            st.session_state.experiments.append(record); st.session_state.models[exp_id] = pipe
            st.success(f"Modelo entrenado y guardado en la sesión: {exp_id}")

    if st.session_state.experiments:
        latest = st.session_state.experiments[-1]
        st.subheader("4. Resultados del último experimento")
        a,b,c,d = st.columns(4)
        a.metric("Accuracy", f"{latest['accuracy']:.2%}")
        b.metric("Precision macro", f"{latest['precision_macro']:.2%}")
        c.metric("Recall macro", f"{latest['recall_macro']:.2%}")
        d.metric("F1 macro", f"{latest['f1_macro']:.2%}")
        st.write("**Desempeño por clase**")
        rpt = latest["report"]
        cls_rows = [{"Clase":cl,"Precision":rpt[cl]["precision"],"Recall":rpt[cl]["recall"],"F1":rpt[cl]["f1-score"],"Soporte":rpt[cl]["support"]} for cl in latest["classes"] if cl in rpt]
        st.dataframe(pd.DataFrame(cls_rows),use_container_width=True)
        st.write("**Matriz de confusión** (filas: real · columnas: predicha)")
        st.dataframe(pd.DataFrame(latest["confusion"],index=latest["classes"],columns=latest["classes"]),use_container_width=True)
        fig,ax = plt.subplots(); ax.imshow(latest["confusion"]); ax.set_xticks(range(len(latest["classes"])),latest["classes"],rotation=45); ax.set_yticks(range(len(latest["classes"])),latest["classes"]); ax.set_xlabel("Predicción"); ax.set_ylabel("Real"); ax.set_title("Matriz de confusión")
        for i in range(len(latest["classes"])):
            for j in range(len(latest["classes"])): ax.text(j,i,str(latest["confusion"][i,j]),ha="center",va="center")
        st.pyplot(fig); plt.close(fig)
        if latest["cv"]:
            cv=latest["cv"]
            st.write(f"**Validación cruzada:** accuracy media {cv['accuracy_mean']:.2%} ± {cv['accuracy_std']:.2%} · F1 macro media {cv['f1_mean']:.2%} ± {cv['f1_std']:.2%}")
            st.bar_chart(pd.DataFrame({"Accuracy por fold":cv["folds"]},index=[f"Fold {i+1}" for i in range(len(cv["folds"]))]))

        st.subheader("5. Comparación de experimentos")
        hist = pd.DataFrame([{k:e[k] for k in ["id","model","features","accuracy","precision_macro","recall_macro","f1_macro"]} for e in st.session_state.experiments])
        st.dataframe(hist,use_container_width=True)
        csv = hist.to_csv(index=False).encode("utf-8")
        st.download_button("Descargar historial CSV",csv,"historial_textlab.csv","text/csv")

        st.subheader("6. Predicción de nuevos textos")
        model_id = st.selectbox("Modelo",list(st.session_state.models.keys()),index=len(st.session_state.models)-1)
        pred_text = st.text_area("Escribe un texto para clasificar")
        if st.button("Predecir") and pred_text.strip():
            pred = st.session_state.models[model_id].predict([pred_text])[0]
            st.success(f"Clase predicha: **{pred}**")
        pred_file = st.file_uploader("O carga un CSV de textos sin etiqueta",type=["csv"],key="pred_csv")
        if pred_file:
            p_df=pd.read_csv(pred_file)
            p_col=st.selectbox("Columna de texto para predecir",p_df.columns,key="pred_col")
            if st.button("Clasificar CSV"):
                p_df["Predicción"] = st.session_state.models[model_id].predict(p_df[p_col].fillna("").astype(str))
                st.dataframe(p_df,use_container_width=True)
                st.download_button("Descargar predicciones",p_df.to_csv(index=False).encode("utf-8"),"predicciones.csv","text/csv")
