import math
import random

input_act = [0.1,0.2,0.3,0.4,0.5,0.6]
hidden_act=[]
output_act=[]

n_input = len(input_act)
hidden_nodes = [5,4,3]
n_Output = 2
n_Hidden_Layers = len(hidden_nodes)
n_nodes = [n_input]+hidden_nodes+[n_Output]

w=[]
b=[]

deltaW = []
deltaB = []

def multLists(A,B):
    if len(A) != len(B):
        raise ValueError("Lists must be of the same length")
    return [a*b for a,b in zip(A,B)]

def initiate_random_parameters():
    for i in range(n_Hidden_Layers+1):
        temp = []
        for j in range(n_nodes[i+1]):
            temp2=[]
            for k in range(n_nodes[i]):
                temp2.append(round(random.uniform(-1,1),4))
            temp.append(temp2)
        w.append(temp)

        temp=[]
        for j in range(n_nodes[i+1]):
            temp.append(round(random.uniform(-1,1),4))
        b.append(temp)

#Activation Functions
def sigmoid(i):
    S=1/(1+math.exp(-1*i))
    return S

def softmax(lst):
    m = max(lst)
    exps = [math.exp(i - m) for i in lst]
    s = sum(exps)
    return [e / s for e in exps]

def propagate_forward():
    global output_act
    global hidden_act
    hidden_act = []
    output_act = []

    for i in range(len(w)):
        temp = []
        if i == 0:
            for j in range(len(w[i])):
                Sum = sigmoid(sum(multLists(input_act, w[i][j]))+b[i][j])
                temp.append(Sum)
            hidden_act.append(temp)

        elif i == len(w)-1:
            for j in range(len(w[i])):
                Sum = sum(multLists(hidden_act[-1], w[i][j]))+b[i][j]
                temp.append(Sum)
            output_act = softmax(temp)      

        else:
            for j in range(len(w[i])):
                Sum = sigmoid(sum(multLists(hidden_act[-1], w[i][j]))+b[i][j])
                temp.append(Sum)    
            hidden_act.append(temp)

def propagate_Backwards():
    global deltaW, deltaB
    deltaW = []
    deltaB = []

    # Initialize the delta values
    Delta = output_act #TBM

    deltaB.append(Delta)
    temp = []
    for i in range(len(Delta)):
        temp2 = []
        for j in range(n_nodes[n_Hidden_Layers]):
            d = Delta[i] * hidden_act[n_Hidden_Layers-1][j]
            temp2.append(d)
        temp.append(temp2)
    deltaW.append(temp)

    for i in range(n_Hidden_Layers):
        temp=[]
        for j in range(n_nodes[n_Hidden_Layers-i]):
            sumDel = 0
            for k in range(n_nodes[n_Hidden_Layers-i+1]):
                d = Delta[k] * w[n_Hidden_Layers-i][k][j]
                sumDel += d
            sumDel *= hidden_act[n_Hidden_Layers-i-1][j]*(1-hidden_act[n_Hidden_Layers-i-1][j])
            temp.append(sumDel)
        Delta = temp

        temp=[]
        for j in range(n_nodes[n_Hidden_Layers-i]):
            temp2=[]
            for k in range(n_nodes[n_Hidden_Layers-i-1]):
                if i == n_Hidden_Layers-1:
                    d = Delta[j] * input_act[k]
                else:
                    d = Delta[j] * hidden_act[n_Hidden_Layers-i-2][k]
                temp2.append(d)
            temp.append(temp2)
            
        deltaW.insert(0, temp)
        deltaB.insert(0, Delta)

initiate_random_parameters()
propagate_forward()
propagate_Backwards()