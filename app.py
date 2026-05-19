import gradio as gr
import pickle
import pandas as pd 
import numpy as np

with open("SVC_MODEL.pkl",'rb') as f:
    model=pickle.load(f)


def drinkable_water_predictor(
        ph,hardness,solids,chloramines,sulfate,
        conductivity,organic_carbon,trihalomethanes,
        turbidity
        ):
    input_data=np.array(
        [[
            ph,hardness,solids,chloramines,sulfate,
            conductivity,organic_carbon,trihalomethanes,turbidity
            ]]
            )
    input_df=pd.DataFrame(
        input_data,columns=[
            "ph","Hardness","Solids","Chloramines","Sulfate","Conductivity",
            "Organic_carbon","Trihalomethanes","Turbidity"
            ]
            )
    prediction=model.predict(input_df)
    if prediction[0]==0:
        return "The water is not drinkable"
    else:
        return "The water is drinkable"
    

inputs=[
    gr.Slider(0.0,14.0,step=0.1,label="PH Level(0-14)"),
    gr.Number(label="Hardness (0-500)"),
    gr.Number(label="Solids (0-100000)"),
    gr.Slider(0.0,10.0,step=0.1,label="Chloramines (0-10)"),
    gr.Number(label="Sulfate (0-1000)"),
    gr.Number(label="Conductivity (0-10000)"),
    gr.Slider(0.0,20.0,step=0.1,label="Organic Carbon (0-20)"),
    gr.Number(label="Trihalomethanes (0-100)"),
    gr.Slider(0.0,10.0,step=0.1,label="Turbidity (0-10)")
]


app=gr.Interface(
        fn=drinkable_water_predictor,
        inputs=inputs,
        outputs="text",
        title="HSC Result Predictor"
)

app.launch()