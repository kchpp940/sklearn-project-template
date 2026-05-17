from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle as shuffle_data

class BaseDataLoader():
    def __init__(self, X_data, y_data, X_data_test, y_data_test, shuffle, test_split, random_state, stratify):
        self.X_data = X_data
        self.y_data = y_data
        self.X_data_test = X_data_test
        self.y_data_test = y_data_test

        if self.X_data_test is self.y_data_test is None:
            if 0 < test_split < 1:
                stratify = self.y_data if stratify else None
                X_train, X_test, y_train, y_test = train_test_split(self.X_data,
                                                                    self.y_data,
                                                                    test_size=test_split,
                                                                    random_state=random_state,
                                                                    shuffle=shuffle,
                                                                    stratify=stratify)
                self.X_train, self.y_train = X_train, y_train
                self.X_test, self.y_test = X_test, y_test
                print("Training and test sets created regarding defined test_split percentage.")
            else:
                self.X_train, self.y_train = self.X_data, self.y_data
                self.X_test, self.y_test = self.X_data, self.y_data
                if shuffle:
                    self.X_train, self.y_train = shuffle_data(self.X_train, self.y_train, random_state=random_state)
                print("Whole dataset is used for training.")

        elif self.X_data_test is not None and self.y_data_test is not None:
            self.X_train, self.y_train = self.X_data, self.y_data
            self.X_test, self.y_test = self.X_data_test, self.y_data_test
            if shuffle:
                self.X_train, self.y_train = shuffle_data(self.X_train, self.y_train, random_state=random_state)
                self.X_test, self.y_test = shuffle_data(self.X_test, self.y_test, random_state=random_state)
            print("For training and testing separate datasets configured will be used.")
        else:
            raise ValueError('Data not configured properly.')

    def get_train_data(self):
        print(f"Number of training instances: {len(self.X_train)}")
        return self.X_train, self.y_train

    def get_test_data(self):
        print(f"Number of test instances: {len(self.X_test)}")
        return self.X_test, self.y_test

    def get_data(self):
        return self.get_train_data()



