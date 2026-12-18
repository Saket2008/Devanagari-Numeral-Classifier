import tkinter as tk
import os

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
    assignColor(row, column, 80)
    assignColor(row+1, column, 60)
    assignColor(row-1, column, 60)
    assignColor(row, column+1, 60)
    assignColor(row, column-1, 60)
    assignColor(row+1, column+1, 40)
    assignColor(row-1, column-1, 40)
    assignColor(row+1, column-1, 40)
    assignColor(row-1, column+1, 40)
    assignColor(row+2, column, 40)
    assignColor(row-2, column, 40)
    assignColor(row, column+2, 40)
    assignColor(row, column-2, 40)

def assignColor(row, column, val):
    if 0 <= column < W and 0 <= row < H:
        v = min(255, grid[row][column]+val)
        grid[row][column] = v
        canvas.itemconfig(rect[row][column], fill=f"#{v:02x}{v:02x}{v:02x}")

def clear_pad():
    for row in range(H):
        for col in range(W):
            grid[row][col] = 0
            canvas.itemconfig(rect[row][col], fill="#000000")

def save(num):
    counter = len(os.listdir(f"media/{num}"))
    suffix = "0" * (4 - len(str(counter))) + str(counter)
    with open(f"media/{num}/{num}_{suffix}.pgm", "wb") as f:
        f.write(f"P5\n{W} {H}\n255\n".encode("ascii"))
        for row in range(H):
            for col in range(W):
                f.write(bytes([grid[row][col]]))

def on_key(event):
    if event.char == 'c':
        clear_pad()
    if event.char.isdigit():
        save(event.char)
        clear_pad()

canvas.bind("<Button-1>", paint)
canvas.bind("<B1-Motion>", paint)
root.bind("<Key>", on_key)
root.mainloop()