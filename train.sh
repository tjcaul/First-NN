#!/bin/bash

if [[ $# != 4 ]]; then
	echo "Usage: $0 <net format> <trials> <learning rate> <error goal>"
	exit
fi

LEN=$(wc -l < training-data)

cat training-data - |
	./ai $1 $2 $((LEN-1)) $3 $4
