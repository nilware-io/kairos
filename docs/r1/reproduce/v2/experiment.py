"""Reproducible synthetic group-held-out validation of timing features.

Run with Python 3 + NumPy. No external datasets, audio, sklearn, or network.
All experiment outputs have an ``experiment-`` prefix beside this script.
This is a controlled feature/implementation test, not a Kairos validation.
"""
from __future__ import annotations
import argparse
import csv
import json
import platform
from pathlib import Path
import numpy as np

SEED = 20261129
SPLIT_SEED = 7919
PERMUTATION_SEED = 314159
BOOTSTRAP_SEED = 271828
GROUPS = 100
DECISIONS = 128
FOLDS = 5
RIDGE = 0.001
BOOTSTRAPS = 4000
FEATURE_NAMES = [
    'sequence_index_div_64', 'sin_sequence_div_4', 'cos_sequence_div_4',
    'sin_sequence_div_16', 'cos_sequence_div_16',
    'log_observed_gap_seconds', 'log1p_elapsed_seconds',
    'sin_current_phase', 'cos_current_phase',
]
MODELS = {
    'S': [0, 1, 2, 3, 4],
    'S_G': [0, 1, 2, 3, 4, 5],
    'S_T': [0, 1, 2, 3, 4, 6],
    'S_W': [0, 1, 2, 3, 4, 5, 6],
    'S_P': [0, 1, 2, 3, 4, 7, 8],
    'S_W_P': list(range(9)),
    'S_W_P_within_session_label_permutation': list(range(9)),
    'S_W_P_global_label_permutation': list(range(9)),
}


def sigmoid(x):
    return np.exp(-np.logaddexp(0.0, -np.asarray(x)))


def generate(seed=SEED, groups=GROUPS, decisions=DECISIONS):
    """Every session has unique speaker/story IDs; no identity crosses folds.

    At decision i, gap_i and elapsed_i have already been observed. The target
    is the NEXT synthetic event's binary class, generated from this prefix.
    There is no look-ahead to the next gap. Fixed transforms have no fitted
    population statistics. Hidden nuisance and label draws use separate RNGs.
    """
    xs=[]; gids=[]; main=[]; null=[]; oracles_main=[]; oracles_null=[]; records=[]
    for g, ss in enumerate(np.random.SeedSequence(seed).spawn(groups)):
        feature_ss, nuisance_ss, main_ss, null_ss = ss.spawn(4)
        rf=np.random.default_rng(feature_ss); rn=np.random.default_rng(nuisance_ss)
        rm=np.random.default_rng(main_ss); rz=np.random.default_rng(null_ss)
        index=np.arange(decisions, dtype=float)
        log_tempo_offset=rf.normal(0, .15)
        log_gap=np.log(.5)+log_tempo_offset+.55*rf.normal(size=decisions)
        gap=np.exp(log_gap); elapsed=np.cumsum(gap)
        initial_phase=rf.uniform(0,2*np.pi); period=rf.uniform(5,9)
        phase=initial_phase+2*np.pi*elapsed/period
        speaker_nuisance=rn.normal(0,.35); story_nuisance=rn.normal(0,.25)
        nuisance=speaker_nuisance+story_nuisance
        pos=(index-63.5)/64
        gap_signal=(log_gap-np.log(.5))/.55
        eta_main=-.25+.45*pos+1.15*gap_signal+1.0*np.sin(phase)+nuisance
        eta_null=-.25+.45*pos+nuisance
        pm=sigmoid(eta_main); pn=sigmoid(eta_null)
        ym=rm.binomial(1,pm); yn=rz.binomial(1,pn)
        x=np.column_stack([index/64,np.sin(index/4),np.cos(index/4),
                           np.sin(index/16),np.cos(index/16),log_gap,
                           np.log1p(elapsed),np.sin(phase),np.cos(phase)])
        xs.append(x);gids.extend([g]*decisions);main.extend(ym);null.extend(yn)
        oracles_main.extend(pm);oracles_null.extend(pn)
        for i in range(decisions):
            records.append({
                'session_id':g,'speaker_id':f'speaker_{g:03d}',
                'story_id':f'story_{g:03d}','decision_index':i,
                'observed_gap_seconds':float(gap[i]),'elapsed_seconds':float(elapsed[i]),
                'current_phase_radians':float(phase[i]),'oscillator_period_seconds':float(period),
                'initial_phase_radians':float(initial_phase),
                'target_main':int(ym[i]),'target_timing_null':int(yn[i]),
                'oracle_probability_main':float(pm[i]),'oracle_probability_timing_null':float(pn[i]),
                'hidden_speaker_nuisance_AUDIT_ONLY':float(speaker_nuisance),
                'hidden_story_nuisance_AUDIT_ONLY':float(story_nuisance),
            })
    return {'X':np.vstack(xs),'groups':np.asarray(gids),
            'targets':{'main':np.asarray(main,dtype=float),'timing_null':np.asarray(null,dtype=float)},
            'oracle':{'main':np.asarray(oracles_main),'timing_null':np.asarray(oracles_null)},
            'records':records}


def logistic_fit(x,y,ridge=RIDGE,max_iter=100,tol=1e-8):
    """Newton fit of mean log loss + ridge/2 ||non-intercept coefficients||².

    Scaling is fitted using the supplied TRAINING matrix only. A line search
    makes the numerical solver robust without any validation-label selection.
    """
    mean=x.mean(axis=0); scale=x.std(axis=0)
    scale=np.where(scale<1e-12,1.,scale)
    z=np.column_stack([np.ones(len(x)),(x-mean)/scale])
    beta=np.zeros(z.shape[1]); penalty=np.ones(z.shape[1]);penalty[0]=0
    def objective(b):
        eta=z@b
        return float(np.mean(np.logaddexp(0,eta)-y*eta)+ridge/2*np.sum(penalty*b*b))
    for iteration in range(1,max_iter+1):
        p=sigmoid(z@beta)
        gradient=z.T@(p-y)/len(y)+ridge*penalty*beta
        if np.max(np.abs(gradient))<tol:break
        weight=np.maximum(p*(1-p),1e-12)
        hessian=(z.T*weight)@z/len(y)+ridge*np.diag(penalty)
        step=np.linalg.solve(hessian,gradient)
        before=objective(beta); rate=1.
        while rate>2**-30:
            candidate=beta-rate*step
            if objective(candidate)<=before-1e-4*rate*float(gradient@step):break
            rate*=.5
        beta=candidate
    final_gradient=z.T@(sigmoid(z@beta)-y)/len(y)+ridge*penalty*beta
    if not np.all(np.isfinite(beta)):raise RuntimeError('Non-finite fitted coefficients')
    if np.max(np.abs(final_gradient))>2e-7:raise RuntimeError('Optimizer did not converge')
    return {'mean':mean,'scale':scale,'beta':beta,'iterations':iteration,
            'max_gradient':float(np.max(np.abs(final_gradient)))}


def predict(fit,x):
    z=np.column_stack([np.ones(len(x)),(x-fit['mean'])/fit['scale']])
    return sigmoid(z@fit['beta'])


def loss_arrays(y,p):
    p=np.clip(p,1e-12,1-1e-12)
    return {'log_loss':-(y*np.log(p)+(1-y)*np.log1p(-p)),
            'brier':(p-y)**2,'accuracy':((p>=.5)==y).astype(float)}


def means(y,p):
    return {k:float(v.mean()) for k,v in loss_arrays(y,p).items()}


def logit(p):
    p=np.clip(p,1e-12,1-1e-12)
    return np.log(p)-np.log1p(-p)


def prediction_diagnostics(predictions,groups,split_groups):
    """Shared-row OOF output diagnostics; not latent semantic geometry."""
    f={name:logit(p) for name,p in predictions.items()}
    dg=f['S_G']-f['S'];dw=f['S_W']-f['S'];dp=f['S_P']-f['S']
    interaction=f['S_W_P']-f['S_W']-f['S_P']+f['S']
    joint_shift=f['S_W_P']-f['S']
    def cosine(a,b):
        den=np.linalg.norm(a)*np.linalg.norm(b)
        return float(a@b/den) if den>0 else None
    def summary(take):
        a=dg[take];b=dp[take];w=dw[take];v=interaction[take];j=joint_shift[take]
        return {'decisions':int(take.sum()),'groups':int(len(np.unique(groups[take]))),
            'gap_phase_shift_cosine':cosine(a,b),
            'gap_phase_shift_centered_correlation':cosine(a-a.mean(),b-b.mean()),
            'wallgap_phase_shift_cosine':cosine(w,b),
            'wallgap_phase_shift_centered_correlation':cosine(w-w.mean(),b-b.mean()),
            'factorial_logit_interaction_rms':float(np.sqrt(np.mean(v*v))),
            'factorial_logit_interaction_mean_absolute':float(np.mean(np.abs(v))),
            'factorial_logit_interaction_signed_mean':float(v.mean()),
            'joint_shift_rms':float(np.sqrt(np.mean(j*j))),
            'interaction_to_joint_shift_rms_ratio':float(np.sqrt(np.mean(v*v)/np.mean(j*j))) if np.mean(j*j)>0 else None}
    return {'population':'All common held-out decision rows; each row predicted only by its group-excluding fold model.',
        'shift_definitions':'dG=logit(p_S_G)-logit(p_S); dW=logit(p_S_W)-logit(p_S); dP=logit(p_S_P)-logit(p_S).',
        'interaction_definition':'I=logit(p_S_W_P)-logit(p_S_W)-logit(p_S_P)+logit(p_S).',
        'interpretation':'Empirical output dependence on this OOF population, not a semantic concept Gram matrix K, representation orthogonality, causal independence, or proof. Models are separately refitted; nonzero I can arise through omitted-variable effects/logistic non-collapsibility even though the generating conditional logit is additive.',
        'all_rows':summary(np.ones(len(groups),dtype=bool)),
        'per_fold':[{'fold':k+1,**summary(np.isin(groups,gs))} for k,gs in enumerate(split_groups)]}


def group_bootstrap_difference(reference,candidate,group_ids,seed):
    # Positive gain means candidate is better for loss and Brier.
    values=np.array([(reference[group_ids==g]-candidate[group_ids==g]).mean()
                     for g in np.unique(group_ids)])
    rng=np.random.default_rng(seed)
    sampled=rng.integers(0,len(values),size=(BOOTSTRAPS,len(values)))
    boots=values[sampled].mean(axis=1)
    ci=np.quantile(boots,[.025,.975])
    return {'mean_gain':float(values.mean()),'ci95_percentile':[float(ci[0]),float(ci[1])],
            'groups':int(len(values)),'positive_group_fraction':float(np.mean(values>0))}


def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def run(out_dir,seed=SEED):
    out_dir.mkdir(parents=True,exist_ok=True)
    data=generate(seed);x=data['X'];gids=data['groups']
    split_groups=np.array_split(np.random.default_rng(SPLIT_SEED).permutation(GROUPS),FOLDS)
    fold_rows=[]; group_rows=[]; summary={};comparisons={}; fit_audit=[];diagnostics={}
    all_predictions={}
    for condition_index,(condition,y) in enumerate(data['targets'].items()):
        summary[condition]={};all_predictions[condition]={}
        for model_index,(model,columns) in enumerate(MODELS.items()):
            oof=np.full(len(y),np.nan)
            for fold,test_groups in enumerate(split_groups):
                test=np.isin(gids,test_groups);train=~test
                assert set(gids[train]).isdisjoint(set(gids[test]))
                # IDs map one-to-one to sessions, so speaker and story overlap are also zero.
                train_index=np.flatnonzero(train); y_train=y[train].copy()
                if model.endswith('within_session_label_permutation'):
                    for g in np.unique(gids[train]):
                        local=np.flatnonzero(gids[train_index]==g)
                        prng=np.random.default_rng(np.random.SeedSequence(
                            [PERMUTATION_SEED,condition_index,fold,int(g)]))
                        y_train[local]=y_train[local][prng.permutation(len(local))]
                elif model.endswith('global_label_permutation'):
                    prng=np.random.default_rng(np.random.SeedSequence(
                        [PERMUTATION_SEED,condition_index,fold,999999]))
                    y_train=y_train[prng.permutation(len(y_train))]
                fit=logistic_fit(x[train][:,columns],y_train)
                predicted=predict(fit,x[test][:,columns]);oof[test]=predicted
                fold_rows.append({'condition':condition,'model':model,'fold':fold+1,
                    'train_groups':int(len(np.unique(gids[train]))),'test_groups':int(len(test_groups)),
                    'train_decisions':int(train.sum()),'test_decisions':int(test.sum()),
                    'test_prevalence':float(y[test].mean()),**means(y[test],predicted),
                    'fit_iterations':fit['iterations'],'fit_max_gradient':fit['max_gradient']})
                fit_audit.append({'condition':condition,'model':model,'fold':fold+1,
                    'feature_names':[FEATURE_NAMES[c] for c in columns],
                    'training_mean':fit['mean'].tolist(),'training_scale':fit['scale'].tolist(),
                    'coefficients_with_intercept':fit['beta'].tolist()})
            assert np.all(np.isfinite(oof))
            all_predictions[condition][model]=oof
            summary[condition][model]=means(y,oof)
            for g in range(GROUPS):
                take=gids==g
                group_rows.append({'condition':condition,'model':model,'session_id':g,
                    'fold':1+next(f for f,gs in enumerate(split_groups) if g in gs),
                    'decisions':int(take.sum()),**means(y[take],oof[take])})
        summary[condition]['oracle_privileged_reference']=means(y,data['oracle'][condition])
        diagnostics[condition]=prediction_diagnostics(all_predictions[condition],gids,split_groups)
        comparisons[condition]={}
        pairs=[('S','S_W'),('S','S_P'),('S','S_W_P'),('S_W','S_W_P'),('S_P','S_W_P'),
               ('S','S_W_P_within_session_label_permutation'),
               ('S','S_W_P_global_label_permutation'),('S','S_G'),('S','S_T'),('S_G','S_W')]
        for pair_index,(reference,candidate) in enumerate(pairs):
            comparisons[condition][candidate+'_versus_'+reference]={}
            lr=loss_arrays(y,all_predictions[condition][reference])
            lc=loss_arrays(y,all_predictions[condition][candidate])
            for metric_index,metric in enumerate(['log_loss','brier']):
                bs=np.random.SeedSequence([BOOTSTRAP_SEED,condition_index,pair_index,metric_index])
                comparisons[condition][candidate+'_versus_'+reference][metric]=group_bootstrap_difference(lr[metric],lc[metric],gids,bs)
    result={
        'status':'completed_synthetic_validation_only',
        'versions':{'python':platform.python_version(),'numpy':np.__version__},
        'seeds':{'generation':seed,'group_split':SPLIT_SEED,'label_permutation':PERMUTATION_SEED,'bootstrap':BOOTSTRAP_SEED},
        'design':{
            'project_scope':'Ancillary synthetic feature-recovery test only. It does not execute prototype stages 0–6, train a Transformer on TinyStories, or consume any real or held-out project stories/audio.',
            'groups':GROUPS,'decisions_per_group':DECISIONS,'total_decisions':GROUPS*DECISIONS,'folds':FOLDS,
            'group_definition':'One session with a unique speaker and a unique story. Neither identity appears in another session or fold.',
            'target':'Binary class of the next synthetic event, predicted after observing the current event gap and clock phase. Not a forecast of an unobserved future gap.',
            'main_logit':'-0.25 + 0.45*((i-63.5)/64) + 1.15*((log(gap_i)-log(0.5))/0.55) + sin(phase_i) + speaker_nuisance + story_nuisance',
            'null_logit':'-0.25 + 0.45*((i-63.5)/64) + speaker_nuisance + story_nuisance',
            'gap_generation':'log(gap_i)=log(0.5)+Normal_group(0,0.15^2)+Normal_event(0,0.55^2)',
            'phase_generation':'phase_i=initial_phase+2*pi*elapsed_i/period; initial_phase Uniform(0,2*pi), period Uniform(5,9) seconds, known at session initialization.',
            'nuisance_generation':'Independent hidden speaker Normal(0,0.35^2) and story Normal(0,0.25^2). Independent RNG from features and targets.',
            'feature_limit':'Group/speaker/story IDs, oracle probabilities and nuisance audit fields never enter predictors.',
            'factorial':'S position backbone, W observed log gap plus log1p elapsed time, P sine/cosine of current phase. S, S_W, S_P, S_W_P use additive logistic predictors without feature interactions. S_G and S_T separately isolate log gap and log1p elapsed time.',
            'phase_interpretation':'Phase is a causal oscillator transform using known initial phase and period. P encodes that public oscillator configuration; W does not separately include those configuration values. The comparison concerns these feature blocks, not a pure re-encoding of identical information. It does not demonstrate physical synchronization or superiority to an expressive time model given the same oscillator configuration.',
            'permutation_controls':'Two controls retain full features. Within-session shuffling of TRAIN labels preserves each session class count and can retain cross-session tempo/class-mean association. Global shuffling of all TRAIN labels destroys that association as well. Test labels remain untouched in both.',
            'control_development_disclosure':'The within-session diagnostic was run first and retained a small benefit. Because that permutation preserves tempo/class-mean structure, a global-training-label control was added and both are reported; no outcome was hidden or used for hyperparameter selection.',
        },
        'training':{'estimator':'L2-penalized binary logistic regression, intercept unpenalized',
            'baseline_scope':'The sequence baseline is a logistic feature model, not a trained Transformer. Results compare fixed feature representations and cannot establish a Transformer architecture advantage.',
            'objective':'mean log loss + 0.001/2 * squared L2 norm of standardized non-intercept coefficients',
            'normalization':'Training-fold mean and population standard deviation only; applied unchanged to held-out groups.',
            'hyperparameter_selection':'None: feature sets and ridge fixed in code before evaluation; no test-based selection.',
            'solver':'Newton iteration with backtracking, maximum 100 iterations, gradient tolerance 1e-8'},
        'split':{'test_group_ids_per_fold':[a.tolist() for a in split_groups],
            'session_speaker_story_overlap_between_train_and_test':0},
        'aggregate_oof_metrics':summary,
        'oof_prediction_diagnostics':diagnostics,
        'metric_definitions':{'log_loss':'Mean -y*log(p)-(1-y)*log(1-p), nats per decision.',
            'brier':'Mean (p-y)^2 for the one binary event probability; not the sum over both class probabilities, which would be twice this value.',
            'accuracy':'Fraction correct at probability threshold 0.5. No threshold tuning.'},
        'paired_group_bootstrap':{'replicates':BOOTSTRAPS,'level':'session/speaker/story group; each group weighted equally',
            'interval':'95% percentile interval over paired group mean metric gains; positive = candidate better',
            'limitations':'Conditional on this one synthetic sample and its fitted out-of-fold predictors. No model refitting inside bootstrap; overlapping CV training sets and generator uncertainty are not fully represented. Not a real-world confidence interval.',
            'comparisons':comparisons},
        'falsification':[
            'Under the signal generator, failure of W to improve over S or of the joint model to improve over W would fail the corresponding positive-control feature-recovery check.',
            'Persistent timing gains under the timing-null generator would require investigation for leakage, confounding, finite-sample false positives, or model-selection artifacts.',
            'The global-training-label permutation should lose signal. Within-session permutation is only a partial control: it preserves class-count/tempo associations and cannot be expected to yield a pure chance predictor.',
            'These controls cannot falsify or verify real Kairos claims, synchronization, speech quality, privacy guarantees, or real-time hardware performance.',
        ],
        'fit_audit':fit_audit,
    }
    (out_dir/'experiment-results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    write_csv(out_dir/'experiment-folds.csv',fold_rows)
    write_csv(out_dir/'experiment-groups.csv',group_rows)
    write_csv(out_dir/'experiment-data.csv',data['records'])
    diagnostic_rows=[]
    for condition,values in diagnostics.items():
        diagnostic_rows.append({'condition':condition,'scope':'all_oof','fold':0,**values['all_rows']})
        for row in values['per_fold']:
            diagnostic_rows.append({'condition':condition,'scope':'fold',**row})
    write_csv(out_dir/'experiment-diagnostics.csv',diagnostic_rows)
    doc=make_document(result)
    (out_dir/'experiment-methods.md').write_text(doc,encoding='utf-8')
    print(json.dumps({'aggregate':summary,'diagnostics':diagnostics,'comparisons':comparisons,
        'outputs':[str((out_dir/f).resolve()) for f in ['experiment-results.json','experiment-folds.csv','experiment-groups.csv','experiment-data.csv','experiment-methods.md']]},ensure_ascii=True))
    return result


def make_document(result):
    a=result['aggregate_oof_metrics'];cs=result['paired_group_bootstrap']['comparisons']
    lines=[
        '# Συνθετικός έλεγχος χρονικών χαρακτηριστικών — αναπαραγώγιμο πείραμα',
        '',
        'Το πείραμα είναι επικουρικός συνθετικός έλεγχος και ανακτά σήματα που εισάγονται σκόπιμα στη γεννήτρια. Δεν εκτελεί τα στάδια 0–6 του πρωτοτύπου, δεν εκπαιδεύει Transformer σε TinyStories και δεν καταναλώνει πραγματικές ιστορίες, τα πέντε παραμύθια ελέγχου ή ήχο. Δεν επικυρώνει τον Καιρό σε πραγματική συνομιλία.',
        '',
        '## Δεδομένα και ετικέτες',
        '',
        'Παράγονται 100 ανεξάρτητες σύνοδοι, καθεμία με μοναδικό ομιλητή και μοναδική ιστορία, και 128 αποφάσεις ανά σύνοδο (12.800 συνολικά). Στη στιγμή i έχουν ήδη παρατηρηθεί το προηγούμενο χρονικό κενό και η τρέχουσα φάση. Ο στόχος είναι η δυαδική κλάση του επόμενου συνθετικού γεγονότος, χωρίς χρήση του μελλοντικού κενού.',
        '',
        'Θέτουμε zᵢ=(i−63,5)/64, xᵢ=(ln δᵢ−ln 0,5)/0,55. Στην κύρια συνθήκη:',
        '',
        'pᵢ = sigmoid(−0,25 + 0,45zᵢ + 1,15xᵢ + sin φᵢ + bομιλητή + bιστορίας), yᵢ~Bernoulli(pᵢ).',
        '',
        'Στη συνθήκη timing-null αφαιρούνται οι δύο όροι κενού και φάσης. Τα κρυφά b έχουν ανεξάρτητες κανονικές κατανομές με τυπικές αποκλίσεις 0,35 και 0,25. Παράγονται από ξεχωριστή γεννήτρια και δεν δίνονται στα μοντέλα. Το log κενό έχει μέσο ln 0,5 συν ανεξάρτητη μετατόπιση συνόδου sd=0,15 και θόρυβο γεγονότος sd=0,55.',
        '',
        'Η φάση προκύπτει από γνωστό ρολόι: φᵢ=φ₀+2πtᵢ/P, με tᵢ το άθροισμα παρατηρημένων κενών, φ₀~Uniform(0,2π) και P~Uniform(5,9) s. Οι παράμετροι του ρολογιού είναι διαθέσιμες από την έναρξη της συνόδου. Το P κωδικοποιεί και αυτή τη γνωστή διαμόρφωση, ενώ το W δεν περιλαμβάνει χωριστά φ₀ και P· συνεπώς δεν συγκρίνουμε απλώς δύο κωδικοποιήσεις ακριβώς ίδιας πληροφορίας. Το όφελος δεν αποτελεί απόδειξη βιολογικού ή φυσικού συντονισμού.',
        '',
        '## Μοντέλα και διάσπαση',
        '',
        'Χρησιμοποιούνται μοντέλα logistic regression. Το S περιλαμβάνει i/64 και sin/cos των i/4 και i/16. Το W προσθέτει ln δᵢ και ln(1+tᵢ). Το P προσθέτει sin φᵢ και cos φᵢ. Ο παραγοντικός έλεγχος συγκρίνει S, S+W, S+P και S+W+P χωρίς αλληλεπιδράσεις. Τα S+G και S+T απομονώνουν χωριστά το κενό και τον συσσωρευμένο χρόνο.',
        '',
        'Δύο έλεγχοι κρατούν πλήρη χαρακτηριστικά και ανακατεύουν μόνο εκπαιδευτικές ετικέτες. Ο εντός συνόδου ανασχηματισμός διατηρεί τα πλήθη κλάσεων ανά σύνοδο και συνεπώς μπορεί να διατηρεί σχέση μεταξύ μέσου ρυθμού και μέσης ετικέτας. Ο ολικός ανασχηματισμός στο train καταστρέφει και αυτή τη σχέση. Οι δοκιμαστικές ετικέτες παραμένουν ανέπαφες. Ο πρώτος έλεγχος εκτελέστηκε αρχικά και διατήρησε μικρό όφελος· αυτό οδήγησε στην προσθήκη του αυστηρότερου ελέγχου. Αναφέρονται και οι δύο χωρίς απόκρυψη αποτελέσματος ή επιλογή υπερπαραμέτρων.',
        '',
        'Πενταπλή διασταυρούμενη επικύρωση κρατά 20 πλήρεις συνόδους εκτός εκπαίδευσης σε κάθε fold. Κανένας ομιλητής ή ιστορία δεν μοιράζεται μεταξύ train και test. Κάθε μετασχηματισμός μέσης τιμής και διασποράς προσαρμόζεται αποκλειστικά στο train. Δεν χρησιμοποιούνται IDs, κρυφοί όροι ή oracle πιθανότητες ως χαρακτηριστικά. Δεν γίνεται επιλογή υπερπαραμέτρων από αποτελέσματα.',
        '',
        'Ο στόχος εκπαίδευσης είναι μέση log loss + 0,001/2 επί το τετράγωνο της νόρμας συντελεστών, χωρίς ποινή στη σταθερά. Newton με backtracking λύνει το πρόβλημα. Seeds: δεδομένα '+str(result['seeds']['generation'])+', διάσπαση 7919, ανακάτεμα 314159, bootstrap 271828.',
        '',
        'Το μοντέλο θέσης είναι γραμμική logistic παλινδρόμηση σε χαρακτηριστικά, όχι εκπαιδευμένος Transformer. Η σύγκριση δεν τεκμηριώνει αρχιτεκτονικό πλεονέκτημα έναντι Transformer. Η log loss μετριέται σε nats ανά απόφαση και το Brier ορίζεται ως μέσο (p−y)² για μία δυαδική πιθανότητα· δεν αθροίζονται δύο κλάσεις.',
        '',
        '## Πραγματικά αποτελέσματα της εκτέλεσης',
        '',
        '| Συνθήκη | Μοντέλο | Log loss (nats/απόφαση) | Brier | Accuracy |',
        '|---|---|---:|---:|---:|',
    ]
    for condition,models in a.items():
        for model,m in models.items():
            lines.append(f"| {condition} | {model} | {m['log_loss']:.6f} | {m['brier']:.6f} | {m['accuracy']:.6f} |")
    gain=a['main']['S']['log_loss']-a['main']['S_W_P']['log_loss']
    phase_gain=a['main']['S_W']['log_loss']-a['main']['S_W_P']['log_loss']
    null_gain=a['timing_null']['S']['log_loss']-a['timing_null']['S_W_P']['log_loss']
    lines+=['','Η oracle αναφορά χρησιμοποιεί τις πραγματικές πιθανότητες της γεννήτριας και γνωρίζει τους κρυφούς όρους. Είναι προνομιούχος αναφορά, όχι εκπαιδευμένο ή εφαρμόσιμο μοντέλο.',
        '',f'Στη θετική συνθήκη, ο κοινός προβλεπτής βελτιώνει τη log loss έναντι θέσης κατά {gain:.6f} nats και έναντι W κατά {phase_gain:.6f} nats. Στη timing-null η αντίστοιχη βελτίωση έναντι θέσης είναι {null_gain:.6f}: τα πρόσθετα χρονικά χαρακτηριστικά δεν βοηθούν. Το κενό μόνο του ανακτά ουσιαστικά όλο το όφελος του W· ο συσσωρευμένος χρόνος δεν προσθέτει σαφές όφελος πέρα από το κενό. Ο ολικός ανασχηματισμός εκπαιδευτικών ετικετών χάνει το σήμα, ενώ ο εντός συνόδου ανασχηματισμός διατηρεί μικρή σχέση σε επίπεδο συνόδου. Αυτά είναι αποτελέσματα του καθορισμένου συνθετικού μηχανισμού.',
        '','## Αβεβαιότητα σε επίπεδο συνόδου','','| Συνθήκη | Σύγκριση | Βελτίωση log loss | 95% διάστημα bootstrap |','|---|---|---:|---|']
    for condition,pairs in cs.items():
        for pair,metrics in pairs.items():
            m=metrics['log_loss'];lo,hi=m['ci95_percentile']
            lines.append(f"| {condition} | {pair} | {m['mean_gain']:.6f} | [{lo:.6f}, {hi:.6f}] |")
    lines += ['','## Διαγνωστικά κοινών OOF προβλέψεων','',
        'Ορίζουμε dG=logit(p_S_G)−logit(p_S), dP=logit(p_S_P)−logit(p_S) και I=logit(p_S_W_P)−logit(p_S_W)−logit(p_S_P)+logit(p_S). Όλα υπολογίζονται στις ίδιες 12.800 γραμμές εκτός εκπαίδευσης.',
        '',
        '| Συνθήκη | cos(dG,dP) | Κεντραρισμένη συσχέτιση | RMS(I) | Μέσο απόλυτο I |',
        '|---|---:|---:|---:|---:|']
    for condition,diag in result['oof_prediction_diagnostics'].items():
        q=diag['all_rows']
        lines.append(f"| {condition} | {q['gap_phase_shift_cosine']:.8f} | {q['gap_phase_shift_centered_correlation']:.8f} | {q['factorial_logit_interaction_rms']:.8f} | {q['factorial_logit_interaction_mean_absolute']:.8f} |")
    lines += ['',
        'Οι αριθμοί περιγράφουν εξάρτηση μεταβολών εξόδου στον συγκεκριμένο πληθυσμό. Δεν είναι σημασιολογικός πίνακας K, ορθογωνιότητα αναπαραστάσεων ή απόδειξη αιτιακής ανεξαρτησίας. Επειδή τα μοντέλα επανεκτιμώνται χωριστά, μη μηδενικό I μπορεί να εμφανιστεί λόγω παραλειπόμενων μεταβλητών και μη συμπτυξιμότητας της logistic παλινδρόμησης, παρότι ο γενετικός logit είναι προσθετικός.']
    lines += [
        '',
        'Τα διαστήματα προκύπτουν από 4.000 επαναδειγματοληψίες ζευγαρωμένων μέσων διαφορών ανά σύνοδο. Δεν γίνεται επανεκπαίδευση μέσα στο bootstrap. Πρόκειται για περιγραφική αβεβαιότητα υπό αυτό το συνθετικό δείγμα και τα σταθερά out-of-fold μοντέλα· η εξάρτηση λόγω κοινών εκπαιδευτικών folds και η αβεβαιότητα της γεννήτριας δεν καλύπτονται πλήρως.',
        '',
        '## Τι θα διέψευδε την τοπική υπόθεση',
        '',
        'Αποτυχία ανάκτησης των γνωστών σημάτων κενού και φάσης θα απέρριπτε τον αντίστοιχο θετικό έλεγχο αυτής της υλοποίησης. Επίμονη βελτίωση χρονικών χαρακτηριστικών στη συνθήκη timing-null ή ισχυρή ανάκτηση μετά το ολικό ανακάτεμα εκπαιδευτικών ετικετών απαιτεί έλεγχο διαρροής, συγχυτικών παραγόντων και πεπερασμένου δείγματος. Ο εντός συνόδου έλεγχος καταστρέφει μόνο την αντιστοίχιση γεγονότων, όχι όλες τις σχέσεις σε επίπεδο συνόδου. Καμία επιτυχία εδώ δεν αποδεικνύει όφελος σε πραγματικό ήχο ή υπεροχή έναντι επαρκώς εκφραστικού μοντέλου χρόνου.',
        '',
        '## Αναπαραγωγή και αρχεία',
        '',
        'Εκτέλεση: `python experiment.py` από οποιονδήποτε κατάλογο με Python και NumPy. Τα αρχεία γράφονται δίπλα στο script, εκτός αν δοθεί `--out-dir`. Το `--seed` αλλάζει μόνο τη γεννήτρια δεδομένων και καταγράφεται στα αποτελέσματα. Η προεπιλεγμένη εκτέλεση είναι ντετερμινιστική.',
        '',
        '- `experiment-results.json`: σχέδιο, seed, κατανομές, αποτελέσματα, διαστήματα και έλεγχος προσαρμοσμένων συντελεστών.',
        '- `experiment-folds.csv`: αποτελέσματα κάθε fold και κάθε μοντέλου.',
        '- `experiment-groups.csv`: αποτελέσματα ανά held-out σύνοδο.',
        '- `experiment-data.csv`: πλήρη συνθετικά δεδομένα για έλεγχο. Στήλες AUDIT_ONLY και oracle αποκλείονται ρητά από τους προβλεπτές.',
        '- `experiment-diagnostics.csv`: συνημίτονο και κεντραρισμένη συσχέτιση μεταβολών logits σε κοινές OOF γραμμές, μαζί με f11−f10−f01+f00. Πρόκειται για εξάρτηση εξόδων του συγκεκριμένου πληθυσμού, όχι σημασιολογικό πίνακα K ή απόδειξη ανεξαρτησίας.',
        '',
    ]
    return '\n'.join(lines)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--seed',type=int,default=SEED)
    args=parser.parse_args()
    run(args.out_dir,args.seed)
