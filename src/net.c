#include "include.h"
#include "net.h"

static size_t count_layers (const char *str);
static void set_layers (struct net *n, const char *str);

void init_net (struct net *n, size_t num_inputs, size_t num_outputs, const char *str) {
	n->num_layers = count_layers(str) + 1;
	if (n->num_layers < 2) {
		fprintf(stderr, "Net initialized with %li layers. Need at least 2!\n", n->num_layers);
		exit(EXIT_FAILURE);
	}

	n->layers = malloc(sizeof(n->layers[0]) * n->num_layers);
	for (size_t i = 0; i < n->num_layers; ++i)
		n->layers[i] = malloc(sizeof(*(n->layers[0])));

	set_layers(n, str);
	n->layers[0]->num_neurons = num_inputs;
	n->layers[n->num_layers - 1]->num_neurons = num_outputs;

	for (size_t i = 0; i < n->num_layers; ++i) {
		size_t input_sz = 0;
	 	size_t output_sz = 0;
		if (i > 0)
			input_sz = n->layers[i-1]->num_neurons;
		if (i < n->num_layers - 1)
			output_sz = n->layers[i+1]->num_neurons;

		init_layer(n->layers[i], input_sz, output_sz);
		if (i > 0)
			link_layers(n->layers[i-1], n->layers[i]);
	}
}

void run_net (struct net *n, const double *inputs, double *outputs) {
	for (size_t i = 0; i < n->layers[0]->num_neurons; ++i)
		n->layers[0]->neurons[i]->output = inputs[i];
	for (size_t i = 1; i < n->num_layers; ++i)
		f_prop_layer(n->layers[i]);
	const struct layer *out_layer = n->layers[n->num_layers-1];
	const size_t num_outputs = out_layer->num_neurons;
	for (size_t i = 0; i < num_outputs; ++i)
		outputs[i] = out_layer->neurons[i]->output;
}

double train_net (struct net *n, const double *expected, double learning_rate) {
	const struct layer *output_l = n->layers[n->num_layers-1];
	b_prop_out_layer(output_l, expected);
	for (size_t i = n->num_layers - 2; i > 0; --i)
		b_prop_layer(n->layers[i]);
	for (size_t i = 1; i < n->num_layers; ++i)
		adjust_layer(n->layers[i], learning_rate);
	
	double error = 0;
	for (size_t i = 0; i < output_l->num_neurons; ++i)
		error += output_l->neurons[i]->output - expected[i];
	return error;
}

void dump_weights (struct net *n) {
	printf("----****----\n");
	for (size_t i = 0; i < n->num_layers; ++i) {
		const struct layer *l = n->layers[i];
		printf("Layer %lu (%s):\n", i, l->functions->name);
		for (size_t j = 0; j < l->num_neurons; ++j) {
			const struct neuron *nu = l->neurons[j];
			printf("  %lu (id #%i):\n", j, nu->id);
			for (size_t k = 0; k < nu->num_inputs; ++k)
				printf("    %+f\n", nu->weights[k]);
			if (nu->num_inputs > 0) //Not input layer
				printf("    %+f (bias)\n", nu->bias_weight);
		}
	}
	printf("----****----\n");
}

static size_t count_layers (const char *str) {
	int ret = 0;
	int offset = 0;
	while (1) {
		++ret;
		int len;
		size_t layer_sz;
		char letter;
		int sret = sscanf(str + offset, "%c%lu%n", &letter, &layer_sz, &len);
		offset += len;
		if (sret < 1) {
			fprintf(stderr, "Invalid layout string\n");
			exit(EXIT_FAILURE);
		} else if (sret == 1)
			return ret;
	}
}

static void set_layers (struct net *n, const char *str) {
	int offset = 0;
	n->layers[0]->functions = pick_activation('i');
	for (int i = 1; ; ++i) {
		size_t layer_sz;
		char letter;
		int len;
		int ret = sscanf(str + offset, "%c%lu%n", &letter, &layer_sz, &len);
		offset += len;

		struct function_pair *pair = pick_activation(letter);
		if (!pair) {
			fprintf(stderr, "Invalid activation '%c'\n", letter);
			exit(EXIT_FAILURE);
		}
		n->layers[i]->functions = pair;

		if (ret == 1) //Output layer
			return;

		n->layers[i]->num_neurons = layer_sz;
	}
}
