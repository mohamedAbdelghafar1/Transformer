import torch
import torch.nn as nn
import math
class InputEmbeddings(nn.Module):

    def __init__(self ,d_model:int ,vocab_size:int):
        super().__init__()
        self.d_model=d_model
        self.vocab_size=vocab_size
        self.embedding=nn.Embedding(vocab_size,d_model)

    def forward(self,x):
        return self.embedding(x) * math.sqrt(self.d_model)

class PositionalEmbeddings(nn.Module):

    def __init__(self,d_model:int,seq_len:int,dropout:float):
        super().__init__()
        self.d_model=d_model
        self.seq_len=seq_len
        self.dropout=nn.Dropout(dropout)

        #Creates Positional matrix
        pe=torch.zeros(seq_len,d_model)
        #create Sequence lenth vector
        position=torch.arange(0,seq_len,dtype=torch.float).unsqueeze(1)

        #the denomenator of the equation
        div_term=torch.exp(torch.arange(0,d_model,2).float() * (math.log(1000.0)/d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0) #Unsqueese adds anew dimention (1, Seq_Len, d_model)

        # annotate buffer so type checkers know it's a Tensor
        self.pe: torch.Tensor = pe
        self.register_buffer('pe', self.pe)

    def forward(self, x):
        x = x + (self.pe[:, :x.shape[1], :]).requires_grad_(False)
        return self.dropout(x)

class LayerNormalization(nn.Module):

    def __init__(self ,eps:float =10**-6):   #eps For numerical stability And avoid devision by 0
        super().__init__()
        self.eps=eps
        self.alpha=nn.Parameter(torch.ones(1))
        self.bias=nn.Parameter(torch.zeros(1))
    
    def forward(self,x):
        mean=x.mean(dim=-1 ,keepdim=True)
        std=x.std(dim=-1 ,keepdim=True)
        return self.alpha * (x-mean) / (std +self.eps) + self.bias

class FeedForward(nn.Module):

    def __init__(self,d_model:int, dff:int,dropout:float):
        super().__init__()
        self.lineaer1=nn.Linear(d_model,dff)
        self.dropout=nn.Dropout(dropout)
        self.lineaer2=nn.Linear(dff,d_model)

    def forward(self,x):
        return self.lineaer2(self.dropout(torch.relu(self.lineaer1(x))))

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model : int ,h:int ,dropout:float) -> None:
        super().__init__()
        self.d_model=d_model
        self.h=h
        assert d_model % h == 0 , "D_model is not divisable by # Heads"
        self.d_k=d_model / h
        self.w_q=nn.Linear(d_model,d_model)
        self.w_k=nn.Linear(d_model,d_model)
        self.w_v=nn.Linear(d_model,d_model)

        self.w_o=nn.Linear(d_model,d_model)
        self.dropout=nn.Dropout(dropout)
    @staticmethod
    def attention(query, key, value, mask, dropout: nn.Dropout):
        d_k = query.shape[-1]

        # (Batch, h, Seq_Len, d_k) -- > (Batch, h, Seq_Len, Seq_Len)
        attention_scores = (query @ key.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            attention_scores.masked_fill_(mask == 0, -1e9)
            attention_scores = attention_scores.softmax(dim = -1) # (Batch, h, seq_len, seq_len)
        if dropout is not None:
            attention_scores = dropout(attention_scores)

        return (attention_scores @ value), attention_scores
    def forward(self,q,k,v,mask):
        query=self.w_q(q)
        key=self.w_k(k)
        value=self.w_v(v)
        # (Batch, Seq_Len, d_model) -- > (Batch, Seq_Len, h, d_k) -- > (Batch, h, Seq_len, d_k)
        query = query.view(query.shape[0], query.shape[1], self.h, self.d_k).transpose(1, 2)
        key = key.view(key.shape[0], key.shape[1], self.h, self.d_k).transpose(1, 2)
        value = value.view(value.shape[0], value.shape[1], self.h, self.d_k).transpose(1, 2)

        x,self.attention_scores=MultiHeadAttention.attention(query,key,value,mask,self.dropout)
        # (Batch, h, Seq_Len, d_k) -- > (Batch, Seq_Len, h, d_K) -- > (Batch, Seq_Len, d_model)
        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.h* self.d_k)

            # (Batch, Seq_Len, d_model) -- > (Batch, Seq_Len, d_mode1>
        return self.w_o(x)
    
class ResidualConnections(nn.Module):
    def __init__(self, dropout:float) -> None:
        super().__init__()
        self.dropout=nn.Dropout(dropout)
        self.norm=LayerNormalization()

    def forward(self,x,sublayer):
        return x+ self.dropout(sublayer(self.norm(x)))