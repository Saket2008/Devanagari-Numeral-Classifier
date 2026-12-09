import math
import random
import numpy as np

input_act = [0.1,0.2,0.3,0.4,0.5,0.6]
hidden_act=[5,6]
output_act=[]

n_input = len(input_act)
hidden_nodes = [5,4,3]
n_Output = 2
n_Hidden_Layers = len(hidden_nodes)
n_nodes = [n_input]+hidden_nodes+[n_Output]

w=[]
b=[]

def multLists(A,B):
    return (np.array(A)*np.array(B)).tolist()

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

initiate_random_parameters()
propagate_forward()
print(hidden_act)
print(output_act)