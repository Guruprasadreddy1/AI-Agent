from transformers import BartForSequenceClassification, BartTokenizer
import torch
import torch.nn.functional as F

class AIModel:
    def __init__(self, model_name="facebook/bart-large-mnli"):
        # Load model and tokenizer directly from Hugging Face Hub
        self.model = BartForSequenceClassification.from_pretrained(model_name)
        self.tokenizer = BartTokenizer.from_pretrained(model_name)

    def predict(self, text):
        # Tokenize input text
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        
        # Make a prediction
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Softmax to get probabilities
        probabilities = F.softmax(outputs.logits, dim=1)
        
        # Get the prediction result (class with the highest probability)
        prediction = torch.argmax(probabilities, dim=1).item()
        
        # Get the confidence (probability of the predicted class)
        confidence = probabilities[0][prediction].item()
        
        return {"intent": prediction, "confidence": confidence}
