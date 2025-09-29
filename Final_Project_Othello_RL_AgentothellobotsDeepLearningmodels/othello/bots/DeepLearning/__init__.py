import numpy as np
import pickle
import os
import time
from othello.OthelloUtil import getValidMoves
from othello.bots.DeepLearning.OthelloModel import OthelloModel
from othello.OthelloGame import OthelloGame
from sklearn.model_selection import train_test_split

class BOT:
    def __init__(self, board_size, *args, **kargs):
        self.board_size = board_size
        self.model = OthelloModel(input_shape=(self.board_size, self.board_size))
        self.collect_gaming_data = False
        self.history = []
        
        # 檢查是否有 model_path 參數並載入預訓練模型
        if 'model_path' in kargs:
            model_path = kargs['model_path']
            if os.path.exists(model_path):
                try:
                    self.model.load_weights(model_path)
                    print(f"Successfully loaded model from {model_path}")
                except Exception as e:
                    print(f"Error loading model from {model_path}: {e}")
                    raise ValueError(f"Failed to load model weights from {model_path}")
            else:
                raise FileNotFoundError(f"Model file {model_path} does not exist")
    
    def getAction(self, game, color):
        predict = self.model.predict(game)
        predict += 1e-30
        valid_positions = getValidMoves(game, color)
        valids = np.zeros((game.size), dtype='int')
        valids[[i[0] * self.board_size + i[1] for i in valid_positions]] = 1
        predict *= valids
        position = np.argmax(predict)
        
        if self.collect_gaming_data:
            tmp = np.zeros_like(predict)
            tmp[position] = 1.0
            self.history.append([np.array(game.copy()), tmp, color])
        
        position = (position // self.board_size, position % self.board_size)
        return position

    def self_play_train(self, args):
        self.collect_gaming_data = True
        def getSymmetries(board, pi):
            pi_board = np.reshape(pi, (len(board), len(board)))
            l = []
            for i in range(1, 5):
                for j in [True, False]:
                    newB = np.rot90(board, i)
                    newPi = np.rot90(pi_board, i)
                    if j:
                        newB = np.fliplr(newB)
                        newPi = np.fliplr(newPi)
                    l += [(newB, list(newPi.ravel()))]
            return l

        def gen_data():
            self.history = []
            history = []
            game = OthelloGame(self.board_size)
            game.play(self, self, verbose=False)
            for step, (board, probs, player) in enumerate(self.history):
                sym = getSymmetries(board, probs)
                for b, p in sym:
                    history.append([b, p, player])
            self.history.clear()
            game_result = game.isEndGame()
            return [(x[0], x[1]) for x in history if (game_result == 0 or x[2] == game_result)]

        data = []
        batch_size = 30
        batch_count = 0
        data_file = 'othello/bots/DeepLearning/data/bot_self_play_data.pkl'

        os.makedirs('othello/bots/DeepLearning/data', exist_ok=True)

        for i in range(args['num_of_generate_data_for_train']):
            print(f'Self playing game {i + 1}/{args["num_of_generate_data_for_train"]}')
            data += gen_data()

            if (i + 1) % batch_size == 0 or (i + 1) == args['num_of_generate_data_for_train']:
                batch_count += 1
                print(f'Saving batch {batch_count} with {len(data)} samples')
                mode = 'ab' if os.path.exists(data_file) else 'wb'
                with open(data_file, mode) as f:
                    pickle.dump(data, f)
                data = []
                print(f'Batch {batch_count} saved, memory cleared')

        self.collect_gaming_data = False

        data = []
        if os.path.exists(data_file):
            with open(data_file, 'rb') as f:
                while True:
                    try:
                        batch_data = pickle.load(f)
                        data.extend(batch_data)
                    except EOFError:
                        break
            print(f'Loaded {len(data)} samples from {data_file}')

        train_data, val_data = train_test_split(data, test_size=args.get('val_split', 0.2), random_state=42)
        print(f'Training with {len(train_data)} training samples and {len(val_data)} validation samples')

        history = self.model.fit(
            train_data=train_data,
            val_data=val_data,
            batch_size=args['batch_size'],
            epochs=args['epochs'],
            early_stopping_patience=args.get('early_stopping_patience', 10),
            lr_reduce_factor=args.get('lr_reduce_factor', 0.5),
            lr_reduce_patience=args.get('lr_reduce_patience', 5),
            min_lr=args.get('min_lr', 1e-8)
        )

        # Save model with timestamp to avoid overwriting
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        model_name = f'model_6x6_{timestamp}.h5'
        model_path = self.model.save_weights(model_name)
        print(f'New model saved as othello/bots/DeepLearning/models/{model_path}')
        return history