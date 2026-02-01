import torch
import torch.nn as nn
from transformers import ViTModel, DistilBertModel, ViTConfig, DistilBertConfig

class XEncoder(nn.Module):
    def __init__(self, model_name='google/vit-base-patch16-224-in21k', pretrained=True):
        super().__init__()
        if pretrained:
            self.vit = ViTModel.from_pretrained(model_name)
        else:
            config = ViTConfig(image_size=224, patch_size=16, num_hidden_layers=4, hidden_size=192, intermediate_size=768, num_attention_heads=4)
            self.vit = ViTModel(config)
            
        self.output_dim = self.vit.config.hidden_size

    def forward(self, images):
        outputs = self.vit(pixel_values=images)
        return outputs.last_hidden_state

class YEncoder(nn.Module):
    def __init__(self, model_name='distilbert-base-uncased', pretrained=True, freeze=True):
        super().__init__()
        if pretrained:
            self.bert = DistilBertModel.from_pretrained(model_name)
        else:
            config = DistilBertConfig(n_layers=2, dim=192, hidden_dim=768, n_heads=4, vocab_size=30522)
            self.bert = DistilBertModel(config)
            
        self.output_dim = self.bert.config.dim
        
        if freeze:
            for param in self.parameters():
                param.requires_grad = False

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state

class JEPA_Predictor(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=384, num_layers=2):
        super().__init__()
        
        self.proj_in = nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.proj_out = nn.Linear(hidden_dim, output_dim) if hidden_dim != output_dim else nn.Identity()

    def forward(self, x):
        x = self.proj_in(x)
        x = self.transformer(x)
        x = self.proj_out(x)
        return x

class VLJEPA(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.x_encoder = XEncoder(pretrained=pretrained)
        self.y_encoder = YEncoder(pretrained=pretrained, freeze=True)
        
        vision_dim = self.x_encoder.output_dim
        text_dim = self.y_encoder.output_dim
        
        self.predictor = JEPA_Predictor(input_dim=vision_dim, output_dim=text_dim)

    def forward(self, images, input_ids, attention_mask):
        x_out = self.x_encoder(images)
        x_global = x_out.mean(dim=1)
        
        with torch.no_grad():
            y_out = self.y_encoder(input_ids, attention_mask)
            y_global = y_out[:, 0, :]
            
        x_global_seq = x_global.unsqueeze(1)
        pred_seq = self.predictor(x_global_seq)
        pred_global = pred_seq.squeeze(1)
        
        return pred_global, y_global

if __name__ == "__main__":
    model = VLJEPA(pretrained=False)
    print("Model initialized.")
    
    dummy_img = torch.randn(2, 3, 224, 224)
    dummy_ids = torch.randint(0, 30000, (2, 16))
    dummy_mask = torch.ones((2, 16))
    
    pred, target = model(dummy_img, dummy_ids, dummy_mask)
    print(f"Prediction shape: {pred.shape}")
    print(f"Target shape: {target.shape}")
