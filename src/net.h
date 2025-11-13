#ifndef NET_H
#define NET_H

#include "include.h"
#include "layer.h"
#include "activate.h"

struct net {
	size_t num_layers;
	struct layer **layers;
};

void init_net (struct net *n, size_t num_inputs, size_t num_outputs, const char *str);
void run_net (struct net *n, const double *inputs, double *outputs);
double train_net (struct net *n, const double *expected, double learning_rate);
void dump_weights (struct net *n);

#endif
