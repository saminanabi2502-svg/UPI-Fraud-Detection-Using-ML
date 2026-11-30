
import gradio as gr
import pandas as pd
import joblib

# Load saved model and encoders
bundle = joblib.load("upi_fraud_model.pkl")

model = bundle["model"]
transaction_encoder = bundle["transaction_encoder"]
payment_encoder = bundle["payment_encoder"]

def predict_fraud(
    amount,
    transaction_type,
    payment_method,
    transaction_time,
    location_mismatch,
    device_change,
    failed_attempts
):

    data = pd.DataFrame([{
        "Amount": amount,
        "Transaction_Type": transaction_encoder.transform(
            [transaction_type]
        )[0],
        "Payment_Method": payment_encoder.transform(
            [payment_method]
        )[0],
        "Transaction_Time": transaction_time,
        "Location_Mismatch": location_mismatch,
        "Device_Change": device_change,
        "Failed_Attempts": failed_attempts
    }])

    prediction = model.predict(data)[0]

    probability = model.predict_proba(data)[0][1]

    if prediction == 1:
        result = "POTENTIAL FRAUD DETECTED"
    else:
        result = "CLASSIFIED AS LEGITIMATE"

    return result, f"{probability * 100:.2f}%"


with gr.Blocks(theme=gr.themes.Soft()) as demo:

    gr.Markdown("# UPI Fraud Detection System")
    gr.Markdown("Machine Learning Based Transaction Analysis")

    amount = gr.Number(
        label="Transaction Amount (Rs.)",
        value=500
    )

    transaction_type = gr.Dropdown(
        ["P2P", "P2M", "Bill Payment"],
        value="P2P",
        label="Transaction Type"
    )

    payment_method = gr.Dropdown(
        ["UPI", "QR Code"],
        value="UPI",
        label="Payment Method"
    )

    transaction_time = gr.Slider(
        0, 23, value=14, step=1,
        label="Transaction Hour"
    )

    location_mismatch = gr.Radio(
        [0, 1], value=0,
        label="Location Mismatch"
    )

    device_change = gr.Radio(
        [0, 1], value=0,
        label="Device Change"
    )

    failed_attempts = gr.Slider(
        0, 4, value=0, step=1,
        label="Failed Attempts"
    )

    button = gr.Button("Detect Fraud", variant="primary")

    result = gr.Textbox(label="Prediction Result")
    probability = gr.Textbox(label="Fraud Probability")

    button.click(
        predict_fraud,
        inputs=[
            amount,
            transaction_type,
            payment_method,
            transaction_time,
            location_mismatch,
            device_change,
            failed_attempts
        ],
        outputs=[result, probability]
    )

    gr.Markdown(
        "Educational prototype using synthetic transaction data."
    )

demo.launch()
