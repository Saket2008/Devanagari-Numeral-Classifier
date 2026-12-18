import math
import random

input_act = []
hidden_act=[]
output_act=[]
desired = 0

def get_input_act(num, fileNum):
    global input_act
    input_act = []

    with open(f"media/{num}/{num}_{fileNum:04d}.pgm","rb") as file:
        header = file.readline().decode("ascii").strip()
        dim = file.readline().decode("ascii").split()
        maxval = file.readline().decode("ascii").strip()
        width = int(dim[0])
        height = int(dim[1])
        bytes_data = [[int.from_bytes(file.read(1)) for i in range(width)] for j in range(height)]

    for i in range(0, height, 2):
        for j in range(0, width, 2):
            avg_val =(bytes_data[i][j]+bytes_data[i][j+1]+bytes_data[i+1][j]+bytes_data[i+1][j+1])/(4*255)
            input_act.append(avg_val)

get_input_act(desired, 0)
hidden_nodes = [200, 100, 50, 25]
n_Output = 10
learning_rate = 0.01

n_input = len(input_act)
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
    Delta = output_act.copy()
    Delta[desired] -= 1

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

def update_parameters(learning_rate):
    for i in range(len(w)):
        for j in range(len(w[i])):
            for k in range(len(w[i][j])):
                w[i][j][k] -= learning_rate * deltaW[i][j][k]
        for j in range(len(b[i])):
            b[i][j] -= learning_rate * deltaB[i][j]

def save_parameters():
    with open("parameters.txt", "w") as f:
        f.write(str(w) + "\n" + str(b))

def load_parameters():
    global w, b
    with open("parameters.txt", "r") as f:
        w = eval(f.readline())
        b = eval(f.readline())

#Execution
initiate_random_parameters()
#load_parameters()
propagate_forward()

for i in range(len(output_act)):
    print(f"Output node {i}: {output_act[i]:.4f}")
print("Desired: ", desired)

eps = 10**(-9) #To prevent infinities
print("Cost: ", -math.log(output_act[desired]+eps))

propagate_Backwards()
update_parameters(learning_rate)
save_parameters()