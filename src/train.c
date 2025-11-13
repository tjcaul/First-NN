#include "include.h"
#include "train.h"

struct data_set *read_train_data (size_t num_points) {
	struct data_set *set = malloc(sizeof(*set));
	set->data = malloc(sizeof(set->data[0]) * num_points);
	set->num_points = num_points;
	if (scanf("/%lu %lu/", &set->num_inputs, &set->num_outputs) != 2) {
		fprintf(stderr, "Invalid training data header.\n");
		exit(EXIT_FAILURE);
	}

	for (size_t i = 0; i < num_points; ++i) {
		struct data_point *point = &set->data[i];
		point->inputs = malloc(set->num_inputs * sizeof(point->inputs[0]));
		point->outputs = malloc(set->num_outputs * sizeof(point->outputs[0]));
		for (size_t j = 0; j < set->num_inputs; ++j) {
			scanf("%lf", &(set->data[i].inputs[j]));
		}
		for (size_t j = 0; j < set->num_outputs; ++j) {
			scanf("%lf", &point->outputs[j]);
		}
	}
	return set;
}

void print_data_set (struct data_set *set) {
	fprintf(stderr, "===DATA SET===\n");
	fprintf(stderr, "set @ %p:\n", set);
	if (set) {
		fprintf(stderr, "\tnum_points=%zd, num_inputs=%zd, num_outputs=%zd, data @ %p = %p\n", set->num_points, set->num_inputs, set->num_outputs, &set->data, set->data);
		for (size_t i = 0; i < set->num_points; ++i) {
			struct data_point *point = &set->data[i];
			fprintf(stderr, "\tpoint #%zd @ %p:\n", i, point);
			if (point) {
				fprintf(stderr, "\t\tinputs @ %p = %p:\n", &point->inputs, point->inputs);
				if (point->inputs) {
					for (size_t j = 0; j < set->num_inputs; ++j)
						fprintf(stderr, "\t\t\t%f\n", point->inputs[j]);
				}
				fprintf(stderr, "\t\toutputs @ %p = %p:\n", &point->outputs, point->outputs);
				if (point->outputs) {
					for (size_t j = 0; j < set->num_outputs; ++j)
						fprintf(stderr, "\t\t\t%f\n", point->outputs[j]);
				}
			}
		}
	}
	fprintf(stderr, "==============\n");
}
void train (struct net *n, struct data_set *data, int trials, double learning_rate, double min_error) {
	size_t average_sz;
	if (trials == 0)
		average_sz = 10000;
	else {
		average_sz = trials / 100;
		if (average_sz == 0)
			average_sz = 1;
	}
	double *errors = malloc(sizeof(double) * average_sz);
	double smallest_err = DBL_MAX;

	const struct layer *out_layer = n->layers[n->num_layers - 1];
	double *outputs = malloc(data->num_outputs * sizeof(out_layer->neurons[0]->output));
	for (unsigned long long int i = 0; i < trials || trials == 0; ++i) {
		const int index = rand() % data->num_points;
		const struct data_point *point = &data->data[index];
		run_net(n, point->inputs, outputs);
		const double error = train_net(n, point->outputs, learning_rate);
		errors[i % average_sz] = fabs(error);

		if ((i+1) % average_sz == 0) {
			double avg_err = 0;
			for (size_t ei = 0; ei < average_sz; ++ei)
				avg_err += errors[ei];
			avg_err /= average_sz;
			if (avg_err < smallest_err * 0.9) {
				smallest_err = avg_err;
				printf("Better error achieved: %.3e\n", avg_err);
			}
			if (avg_err < min_error) {
				printf("Min error reached: %.3e (%.2fM trials)\n", avg_err, (double)(i + 1)/1000000.0);
				break;
			}
		}
	}
	dump_weights(n);
}
