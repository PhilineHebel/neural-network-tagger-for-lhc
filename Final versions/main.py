from train_MLP import run_MLP
from test_performance import run_test_performance
from apply_NN import apply_nn

def main():

    MLP_model = run_MLP()
    performance = run_test_performance(MLP_model)
    #apply_nn(MLP_model, performance)

if __name__ == "__main__":
    main()