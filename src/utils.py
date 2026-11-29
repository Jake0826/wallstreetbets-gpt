import torch 
from torch.utils.data import Dataset, DataLoader 
import os
from pathlib import Path
from tqdm import tqdm 

'''
Dataloader helpers
'''
class WSB_Dataset(Dataset):
    def __init__(self, token_ids, max_length: int=256, stride: int=128):
        self.input_ids = []
        self.target_ids = []

        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i+max_length]      
            output_chunk = token_ids[i+1:i+max_length+1]

            self.input_ids.append(torch.tensor(input_chunk, dtype=torch.long))      
            self.target_ids.append(torch.tensor(output_chunk, dtype=torch.long))
  
    def __len__(self):
        return len(self.input_ids)
  
    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]
  
def create_dataloader(
    token_ids,
    batch_size=32, 
    max_length=256, 
    stride=128, 
):
    dataset = WSB_Dataset(token_ids, max_length, stride)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True
    )
    return dataloader

'''
Train and test loop
'''
def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)
    return encoded_tensor

def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0)
    return tokenizer.decode(flat.tolist())

def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())

def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss#.item()
        else:
            break
    return total_loss / num_batches


def generate_text_topk(model, idx, max_new_tokens, context_size, temperature=1.0, top_k=50, eos_id=257):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)[:, -1, :]

        # Top-k 
        top_logits, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        min_val = top_logits[:, -1:].expand_as(logits)
        logits = logits.masked_fill(logits < min_val, float('-inf'))

        # Temperature  
        probas = torch.softmax(logits / temperature, dim=-1)
        idx_next = torch.multinomial(probas, num_samples=1)

        # Check for EOS
        if eos_id is not None and (idx_next == eos_id).all():
            break
        
        idx = torch.cat((idx, idx_next), dim=1)
    
    return idx


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, eval_iter)
        test_loss = calc_loss_loader(val_loader, model, device, eval_iter)

    return train_loss, test_loss

def generate_and_print_sample(model, tokenizer, cfg, device, start_context):
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text_topk(
            model, 
            encoded, 
            cfg['max_new_tokens'], 
            cfg['context_length'],
            cfg['temperature'],
            cfg['top_k_sample'],
            eos_id=tokenizer.special_token_to_id.get('<|endoftext|>')
        )

    decoded = token_ids_to_text(token_ids, tokenizer).replace("\n", " ")
    print(decoded)
    return decoded


def train_model(model, cfg, train_loader, val_loader, optimizer, device, 
                tokenizer, start_context='"<|startoftext|>"'):
    Path(cfg['save_path']).mkdir(parents=True, exist_ok=True)
    
    train_losses, val_losses, track_tokens_seen = [], [], []
    generated_samples = []
    tokens_seen, global_step = 0, -1

    for epoch in tqdm(range(cfg['num_epochs'])):
        model.train() 
        
        for input_batch, target_batch in (train_loader):
            optimizer.zero_grad() 
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward() 
            optimizer.step() 
            tokens_seen += input_batch.numel() 
            global_step += 1

            if global_step % cfg['eval_freq'] == 0: 
                model.eval()

                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, cfg['eval_iter'])
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, "
                      f"Val loss {val_loss:.3f}, "
                      f"Tokens seen {tokens_seen:,}")
                
                model.train()

        model.eval()
        generated_text = generate_and_print_sample(
            model, tokenizer, cfg, device, start_context
        )
        generated_samples.append({
            'epoch': epoch + 1,
            'global_step': global_step,
            'tokens_seen': tokens_seen,
            'text': generated_text
        })

        # Save weights: last epoch, plus best-so-far by validation loss
        torch.save(model.state_dict(), Path(cfg['save_path']) / 'last.pt')
        if val_losses and val_losses[-1] <= min(val_losses):
            torch.save(model.state_dict(), Path(cfg['save_path']) / 'best.pt')
        model.train()
        
    return train_losses, val_losses, track_tokens_seen, generated_samples



# import matplotlib.pyplot as plt
# from matplotlib.ticker import MaxNLocator

# def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses):
#   fig, ax1 = plt.subplots(figsize=(5, 3))

#   #Plot train, val losses
#   ax1.plot(epochs_seen, train_losses, label='Training Loss')
#   ax1.plot(epochs_seen, val_losses, linestyle='-.', label='Validation Loss')
#   ax1.set_xlabel('Epochs')
#   ax1.set_ylabel('Loss')
#   ax1.legend(loc='upper right')
#   ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

#   ax2 = ax1.twiny()
#   ax2.plot(tokens_seen, train_losses, alpha=0) #this simply adds the x axis label on the top
#   ax2.set_xlabel('Tokens seen')

#   fig.tight_layout()
#   plt.savefig('loss-plot.pdf')
#   plt.show() 

# epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))
# plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses)


  