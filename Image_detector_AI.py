import math
import random
from networkx import nodes
import numpy as np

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
#print(hidden_act)
#print(output_act)

def weightGrad(layer, n1):
    nodes = n_nodes[layer+1:]
    count = 1

    for n in nodes:
        count *= n

    cumMul =[]
    for i in range(len(nodes)):
        mul = 1
        for j in range(i):
            mul *= nodes[j]
        cumMul.append(mul)

    if layer == n_Hidden_Layers+1:
        const = (output_act[n1]) #TBM
    else:
        const = hidden_act[layer-1][n1]*(1-hidden_act[layer-1][n1])

    summ = 0
    for i in range(count):
        prod = 1
        for j in range(len(nodes)):
            if j == 0:
                index0 = n1
            else:
                index0 = i//cumMul[j-1]%nodes[j-1]
            index1 = i//cumMul[j]%nodes[j]

            if j == len(nodes)-1:
                prod *= (output_act[index1])*w[layer+j][index1][index0] #TBM
            else:
                prod *= hidden_act[layer+j][index1]*(1-hidden_act[layer+j][index1])*w[layer+j][index1][index0]
        summ += prod
    summ *= const
    deltaW = []
    if layer == 1:
        for i in range(len(input_act)):
            deltaW.append(summ*input_act[i])
    else:
        for i in range(len(hidden_act[layer-2])):
            deltaW.append(summ*hidden_act[layer-2][i])
    return deltaW