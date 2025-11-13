#include "include.h"
#include "train.h"

int main (int argc, char **argv) {
	srand(time(NULL));

	if (argc != 6) {
		fprintf(stderr, "Usage: %s <net format> <trials> <data points> <learning rate> <error goal>\n", argv[0]);
		exit(EXIT_FAILURE);
	}

	int trials, hidden_num;
	size_t data_sz;
	double learning_rate, minimum_error;
	sscanf(argv[2], "%d", &trials);
	sscanf(argv[3], "%zd", &data_sz);
	sscanf(argv[4], "%lf", &learning_rate);
	sscanf(argv[5], "%lf", &minimum_error);

	struct data_set *data = read_train_data(data_sz);

	struct net net;
	init_net(&net, data->num_inputs, data->num_outputs, argv[1]);

	train(&net, data, trials, learning_rate, minimum_error);

	while (1) {
		double *inputs = malloc(sizeof(inputs[0]) * data->num_inputs);
		double *outputs = malloc(sizeof(outputs[0]) * data->num_outputs);
		for (size_t i = 0; i < data->num_inputs; ++i) {
			while (1) {
				int ret = scanf("%lf", &inputs[i]);
				if (ret == EOF)
					exit(EXIT_SUCCESS);
				else if (ret == 1)
						break;
				else
					printf("Invalid input; try again.\n");
			}
		}
		run_net(&net, inputs, outputs);
		putchar('=');
		for (size_t i = 0; i < data->num_outputs; ++i)
			printf(" %.6f", outputs[i]);
		putchar('\n');
	}
	return 0;
}
