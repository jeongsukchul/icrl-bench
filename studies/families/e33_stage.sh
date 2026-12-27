source "$(dirname "$0")/env.sh"
for i in {1..100}; do
 if [[ $(find "$res/logs" -name 'replay-E33-*.rc' |wc -l) -ge 4 ]]; then break; fi
 sleep 4
done
for t in train0 train1 val ID OOD; do test -s "$res/models/E33/$t.npz";done
for s in 42 43 44;do bash "$p/launch.sh" features-E33-$s bash "$p/device.sh" "$((s-38))" E33-$s e33_features.py; done
sleep 3
"$PY" -Bu "$p/e33_queries.py"
