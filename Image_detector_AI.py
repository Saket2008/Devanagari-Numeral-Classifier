import math
import random
import tkinter as tk
import os

#Initialise activation lists
input_act = []
hidden_act=[]
output_act=[]
eps = 10**(-9) #To prevent infinities

#Variables
hidden_nodes = [64, 32] #Architecture of the neural network
n_Output = 10 #Number of output nodes
n_input = 625 #Number of input nodes

#Learning rate parameters
max_learning_rate = 0.3
min_learning_rate = 0.03

n_Hidden_Layers = len(hidden_nodes)
n_nodes = [n_input]+hidden_nodes+[n_Output]

#Initialize weights and biases lists
w=[]
b=[]
deltaW = []
deltaB = []

def get_input_act(num, fileNum):
    global input_act
    input_act = []

    #Read the PGM file and extract pixel values
    with open(f"media/{num}/{num}_{fileNum:04d}.pgm","rb") as file:
        header = file.readline().decode("ascii").strip()
        dim = file.readline().decode("ascii").split()
        maxval = file.readline().decode("ascii").strip()
        width = int(dim[0])
        height = int(dim[1])
        bytes_data = [[int.from_bytes(file.read(1)) for i in range(width)] for j in range(height)]

    #Calculate the average pixel value for each 2x2 block
    for i in range(0, height, 2):
        for j in range(0, width, 2):
            avg_val =(bytes_data[i][j]+bytes_data[i][j+1]+bytes_data[i+1][j]+bytes_data[i+1][j+1])/(4*255)
            input_act.append(avg_val)

def multLists(A,B):
    if len(A) != len(B):
        raise ValueError("Lists must be of the same length")
    return [a*b for a,b in zip(A,B)]

def initiate_random_parameters():
    w.clear()
    b.clear()

    #Initialize weights and biases for each layer using Xavier initialization
    for i in range(n_Hidden_Layers+1):
        temp = []
        limit = math.sqrt(6/(n_nodes[i]+n_nodes[i+1]))
        for j in range(n_nodes[i+1]):
            temp2=[]
            for k in range(n_nodes[i]):
                temp2.append(round(random.uniform(-limit,limit),4))
            temp.append(temp2)
        w.append(temp)

        temp=[]
        for j in range(n_nodes[i+1]):
            temp.append(round(random.uniform(-limit,limit),4))
        b.append(temp)

#Activation Functions
def sigmoid(i):
    if i >= 0:
        S=1/(1+math.exp(-1*i))
    else:
        S=math.exp(i)/(1+math.exp(i)) #To prevent overflow errors
    return S

def softmax(lst):
    m = max(lst)
    exps = [math.exp(i - m) for i in lst]
    s = sum(exps)
    return [e / s for e in exps]

#Not used in this project, but can be used for ReLU activation
def relu(i):
    return max(0, i)
#-----------------

def propagate_forward():
    global output_act
    global hidden_act
    hidden_act = []
    output_act = []

    #Propagate the input through the network layer by layer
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

    #Initialize the delta values
    Delta = output_act.copy()
    Delta[desired] -= 1

    #Calculate the gradients for weights and biases layer by layer

    #For output layer
    temp = []
    for i in range(len(Delta)):
        temp2 = []
        for j in range(n_nodes[n_Hidden_Layers]):
            d = Delta[i] * hidden_act[n_Hidden_Layers-1][j]
            temp2.append(d)
        temp.append(temp2)

    deltaW.append(temp)
    deltaB.append(Delta)

    #For hidden layers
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

#Update the weights and biases
def update_parameters(learning_rate):
    for i in range(len(w)):
        for j in range(len(w[i])):
            for k in range(len(w[i][j])):
                w[i][j][k] -= learning_rate * deltaW[i][j][k]
        for j in range(len(b[i])):
            b[i][j] -= learning_rate * deltaB[i][j]

#Save the weights and biases to a file
def save_parameters():
    with open("parameters.txt", "w") as f:
        f.write(str(w) + "\n" + str(b))

#Load the weights and biases from the saved file
def load_parameters():
    global w, b
    with open("parameters.txt", "r") as f:
        w = eval(f.readline())
        b = eval(f.readline())

#Create the drawing canvas for user input
def createCanvas():
    global W, H, Scale
    global root, canvas, grid, rect
    W = 50
    H = 50
    Scale = 10

    root = tk.Tk()
    root.title("Drawing Pad")
    canvas = tk.Canvas(root, width=W * Scale, height=H * Scale, bg="black")
    canvas.pack()
    root.resizable(False, False)

    grid = [[0 for _ in range(W)] for _ in range(H)]
    rect = [[0 for _ in range(W)] for _ in range(H)]

    for row in range(H):
        for col in range(W):
            x1 = col * Scale
            y1 = row * Scale
            x2 = x1 + Scale
            y2 = y1 + Scale
            rect_ID = canvas.create_rectangle(x1, y1, x2, y2, fill="#000000", outline="")
            rect[row][col] = rect_ID

def paint(event):
    column = event.x // Scale
    row = event.y // Scale
    for i in range(-1,2):
        for j in range(-1,2):
            assignColor(row+i, column+j)

def assignColor(row, column):
    if 0 <= column < W and 0 <= row < H:
        v = 255
        grid[row][column] = v
        canvas.itemconfig(rect[row][column], fill=f"#{v:02x}{v:02x}{v:02x}")

def clear_pad():
    for row in range(H):
        for col in range(W):
            grid[row][col] = 0
            canvas.itemconfig(rect[row][col], fill="#000000")

def on_key(event):
    if event.char == 'c':
        clear_pad()
    if event.char.isdigit():
        save(event.char)

def save(num):
    global desired, input_act
    desired = int(num)
    input_act.clear()
    for i in range(0, H, 2):
        for j in range(0, W, 2):
            avg_val =(grid[i][j]+grid[i][j+1]+grid[i+1][j]+grid[i+1][j+1])/(4*255)
            input_act.append(avg_val)

    propagate_forward()

    #for i in range(len(output_act)):
    #    print(f"Output {i}: {output_act[i]:.4f}")
            
    print("Desired Output: ", desired)
    print("Predicted Output: ", output_act.index(max(output_act)))
    print("Deviation: ", -math.log(output_act[desired]+eps))
    print("Confidence: ", round(max(output_act)*100, 2), "%")
    print("Confidence in desired output: ", round(output_act[desired]*100, 2), "%")
    print()

    clear_pad()

#Testing the AI with user input
def test():
    createCanvas()
    load_parameters()

    canvas.bind("<Button-1>", paint)
    canvas.bind("<B1-Motion>", paint)
    root.bind("<Key>", on_key)
    root.mainloop()

#Execute the training process
def execute(item):
    global desired

    Cost = 0
    nums = [0,1,2,3,4,5,6,7,8,9]
    nums = random.sample(nums, len(nums)) #Randomize the order of numbers

    print(f"Training for item {item}...")

    for i in nums:
        desired = i
        
        get_input_act(desired, item)
        propagate_forward()
        #for i in range(len(output_act)):
        #    print(f"Output {i}: {output_act[i]:.4f}")
        c = -math.log(output_act[desired]+eps)
        Cost += c
        
        print("Desired Output: ", desired)
        print("Predicted Output: ", output_act.index(max(output_act)))
        print("Deviation: ", c)
        print()
        propagate_Backwards()
        update_parameters(learning_rate)

    print("Average Deviation: ", Cost/10)
    print()

#Execution
file_count = [len(os.listdir(f"media/{i}")) for i in range(10)]
counter = min(file_count)

iterations = 10 #Number of iterations for training on same dataset
for iter in range(iterations):
    print(f"Iteration {iter+1} of {iterations}:")

    if iter == 0:
        initiate_random_parameters()
    else:
        load_parameters()

    rotate = random.randint(0, counter-1) #Randomly rotate the order of training files
    learning_rate = min_learning_rate + 0.5*(max_learning_rate-min_learning_rate) * (1 + math.cos(math.pi * iter/(iterations-1))) #Cosine annealing learning rate

    for f in range(counter):
        execute((f+rotate) % counter)

    save_parameters()

#Testing AI
test()