#!/bin/bash

if [[ $# != 3 ]]; then
	echo "Usage: $0 <test> <range> <count>"
	exit
fi

if ! [[ -f "tests/$1" ]]; then
	echo "Test '$1' not found"
	exit
fi

"tests/$1" header > training-data
NUM_ARGS=$("tests/$1" header | sed -E 's#/([0-9]*).*#\1#')

for i in $(seq 1 $3); do
	ARGS=$(
		for j in $(seq 1 $NUM_ARGS); do
			bc -e "scale=16" -e "irand($2)/$2"
		done
	)
	echo $ARGS $("tests/$1" $ARGS) >> training-data
done
