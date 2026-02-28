from train_MLP import run_MLP1
from train_MLP_2 import run_MLP2
from test_performance import run_test_performance
from apply_NN import apply_nn

def main():

    MLP_model1 = run_MLP1()
    performance1 = run_test_performance(MLP_model1)
    apply_nn(MLP_model1, performance1)

    MLP_model2 = run_MLP2()
    performance2 = run_test_performance(MLP_model2)
    apply_nn(MLP_model2, performance2)

if __name__ == "__main__":
    main()