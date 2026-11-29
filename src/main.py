import torch 

def generate_text_simple(model, idx, max_new_tokens, context_size):
  # idx is (batch, n_tokens) array of indices in the current context
  for _ in range(max_new_tokens):

    #cut out context side 
    idx_cond = idx[:, -context_size:]
    model.eval()
    with torch.no_grad():
      #(B, seq_len, vocab_size)
      logits = model(idx_cond) 
    
    logits = logits[:, -1, :]
    probas = torch.softmax(logits, dim=-1)
    idx_next = torch.argmax(probas, dim=-1, keepdim=True)

    idx = torch.cat((idx, idx_next), dim=1)
  
  return idx
  

