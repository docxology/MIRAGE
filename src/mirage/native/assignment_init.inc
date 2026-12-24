Alignment map(alignment_id, dir, arm);
if (arm == "pose") {
  ifstream labels(inputs / ("pose" + to_string(id) + ".dat"), ios::binary);
  map.pose.resize(W);
  readarr(labels, map.pose);
}
