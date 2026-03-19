import json
import torch
import torch.nn as nn
import torch.optim as optim

# -----------------------
# Load Dataset
# -----------------------
with open("data.json", "r") as f:
    dataset = json.load(f)["data"]

data = [(d["input"], d["output"]) for d in dataset]

# -----------------------
# Hyperparameters
# -----------------------
vocab_size = 5000
embed_size = 64
heads = 2
lr = 0.001
epochs = 300

# -----------------------
# Model
# -----------------------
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

model = MiniTransformer()

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=lr)

# -----------------------
# Training
# -----------------------
for epoch in range(epochs):
    total_loss = 0

    for inp, out in data:
        inp = torch.tensor(inp).unsqueeze(0)
        out = torch.tensor(out).unsqueeze(0)

        preds = model(inp)

        loss = criterion(
            preds.view(-1, vocab_size),
            out.view(-1)
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    if epoch % 50 == 0:
        print(f"Epoch {epoch}, Loss: {total_loss:.4f}")

#Save the model
torch.save(model.state_dict(), "little_transformer.pth")
# -----------------------
# Testing Function
# -----------------------
def predict(seq):
    x = torch.tensor(seq).unsqueeze(0)
    preds = model(x)
    out = preds.argmax(dim=-1)
    return out.squeeze().tolist()

# -----------------------
# Test
# -----------------------
# print("\nTesting:")
# print("Input: [1,2,3] →", predict([1,2,3]))
# print("Input: [10,20,30] →", predict([10,20,30]))
# print("Input: [100,200,300] →", predict([100,200,300]))