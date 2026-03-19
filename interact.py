import torch
import torch.nn as nn

# -----------------------
# Same model definition (IMPORTANT)
# -----------------------
vocab_size = 5000
embed_size = 64
heads = 2

class MiniTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.attn = nn.MultiheadAttention(embed_size, heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_size)
        self.fc = nn.Linear(embed_size, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        attn_out, _ = self.attn(x, x, x)
        x = self.norm(x + attn_out)
        out = self.fc(x)
        return out

# -----------------------
# Load model
# -----------------------
model = MiniTransformer()
model.load_state_dict(torch.load("little_transformer.pth"))
model.eval()

# -----------------------
# Prediction function
# -----------------------
def predict(seq):
    x = torch.tensor(seq).unsqueeze(0)
    with torch.no_grad():
        preds = model(x)
    out = preds.argmax(dim=-1)
    return out.squeeze().tolist()

# -----------------------
# CLI Loop
# -----------------------
print("Enter numbers like: 1 2 3 (type 'exit' to quit)\n")

while True:
    user_input = input("Input: ")

    if user_input.lower() == "exit":
        break

    try:
        seq = list(map(int, user_input.strip().split()))
        output = predict(seq)
        print("Output:", output)

    except:
        print("Invalid input. Try again.")