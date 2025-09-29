import numpy as np
import time
import matplotlib.pyplot as plt
from othello import OthelloGame
from othello.bots.DeepLearning import BOT
import os

class Human:
    def getAction(self, game, color):
        print('input coordinate:', end='')
        coor = input()
        return (int(coor[1])-1, ord(coor[0])-ord('A'))

BOARD_SIZE = 6

# 確保模型目錄存在
os.makedirs('othello/bots/DeepLearning/models', exist_ok=True)
os.makedirs('othello/bots/DeepLearning/data', exist_ok=True)

# 初始化新模型並訓練
bot = BOT(board_size=BOARD_SIZE)

args = {
    'num_of_generate_data_for_train': 100,
    'epochs': 70,
    'batch_size': 64,
    'verbose': False,
    'val_split': 0.2,
    'early_stopping_patience': 5,
    'lr_reduce_factor': 0.5,
    'lr_reduce_patience': 3,
    'min_lr': 1e-5
}
history = bot.self_play_train(args)
print('New model training completed')
print(f"Final training loss: {history.history['loss'][-1]:.4f}")
print(f"Final validation loss: {history.history['val_loss'][-1]:.4f}")
print(f"Final training accuracy: {history.history['accuracy'][-1]:.4f}")
print(f"Final validation accuracy: {history.history['val_accuracy'][-1]:.4f}")

# 生成並保存圖表
plt.figure(figsize=(12, 8))
plt.subplot(2, 1, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training and Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.subplot(2, 1, 2)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.tight_layout()
plt.savefig('othello/bots/DeepLearning/data/training_metrics.png')
plt.close()
print('Training metrics plot saved as training_metrics.png')

# 函數：計算模型損失和準確率
def evaluate_metrics(bot, test_data):
    input_boards, target_policys = list(zip(*test_data))
    input_boards = np.array(input_boards)
    target_policys = np.array(target_policys)
    metrics = bot.model.model.evaluate(x=input_boards, y=target_policys, verbose=0, return_dict=True)
    return metrics['loss'], metrics['accuracy']

# 生成測試數據並計算勝率
bot.collect_gaming_data = True
test_data = []
wins = 0
num_test_games = 10
for i in range(num_test_games):
    print(f'Generating test game {i+1}/{num_test_games}')
    game = OthelloGame(BOARD_SIZE)
    result = game.play(bot, bot, verbose=False)
    test_data += [(x[0], x[1]) for x in bot.history if game.isEndGame() == 0 or x[2] == game.isEndGame()]
    if result == 1 or result == -1:
        wins += 1
bot.collect_gaming_data = False
print(f'Generated {len(test_data)} test samples')
print(f"New model win rate: {wins/num_test_games*100:.2f}% ({wins}/{num_test_games} games)")

# 計算新模型的損失和準確率
print('Evaluating new model metrics...')
new_loss, new_acc = evaluate_metrics(bot, test_data)
print(f'New model loss: {new_loss:.4f}, accuracy: {new_acc:.4f}')

# 推理時間測試
test_board = OthelloGame(BOARD_SIZE).clone()
num_inferences = 10
print('\nTesting inference time...')
start_time = time.time()
for _ in range(num_inferences):
    bot.getAction(test_board, OthelloGame.BLACK)
new_time = time.time() - start_time
print(f"New model inference time ({num_inferences} runs): {new_time:.2f} seconds")