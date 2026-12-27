source "$(dirname "$0")/env.sh"
for gpu in 4 5 6;do
  s=$((gpu+38))
  (
   uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
   exec 6>>"$HOME/.icrl-$uuid.lock"
   flock -n 6 || exit 8
   timeout 710 bash "$p/device.sh" "$gpu" E129-$((200+s)) residual_tail.py
  ) >"$res/logs/residual-tail-$s.log" 2>&1 &
done
wait
