#ifndef TRAIN_H
#define TRAIN_H

#include "include.h"
#include "net.h"

struct data_point {
	double *inputs;
	double *outputs;
};

struct data_set {
	size_t num_inputs, num_outputs;
	size_t num_points;
	struct data_point *data;
};
	

struct data_set *read_train_data (size_t num_points);
void print_data_set (struct data_set *set); //Prints the whole data_set structure and its members for debugging
void train (struct net *n, struct data_set *data, int trials, double learning_rate, double min_error);

#endif
