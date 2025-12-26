import pickle, os, pprint
p = os.path.join("model","model_data.pkl")
if not os.path.exists(p):
    print("NOT FOUND:", p)
else:
    with open(p,'rb') as f:
        md = pickle.load(f)
    print("TYPE:", type(md))
    try:
        print("KEYS:", list(md.keys()))
    except Exception as e:
        print("Could not list keys:", e)
    for k in list(md.keys())[:20]:
        v = md[k]
        print(f"- {k} : {type(v)}")
        # For arrays, print shape
        try:
            import numpy as _np
            if _np and hasattr(v, 'shape'):
                print(f"   shape: {_np.array(v).shape}")
        except Exception:
            pass
