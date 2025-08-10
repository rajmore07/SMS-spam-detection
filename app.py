import streamlit as st
import pickle
import nltk
from nltk.corpus import stopwords
import string
from nltk.stem.porter import PorterStemmer

ps=PorterStemmer()
ps.stem('learning')
stopwords.words('english')

def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)
    y = []
    for i in text:
        if i.isalnum():
            y.append(i)
    text = y[:]
    y.clear()

    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)

tfidf=pickle.load(open('Vectorization.pkl','rb'))
model=pickle.load(open('mnb.pkl','rb'))

st.title('Email/SMS spam classifier')

input_sms=st.text_input("Enter the message")


if st.button('Predict'):
    # preprocessing
    transformed_sms=transform_text(input_sms)

    # Vectorize
    vector_input=tfidf.transform([transformed_sms])

    # Predict
    result=model.predict(vector_input)[0]

    # Display
    if result==1:
        st.header("Spam")
    else:
        st.header("Not Spam")
